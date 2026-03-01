"""Download H3WB dataset files into data/ directory.

The H3WB dataset is hosted on Google Drive. This script downloads:
  - The JSON annotations (2Dto3D_train.json) containing 2D+3D keypoints
  - Optionally the test set files

Since Google Drive links require special handling, we use gdown.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from config import DATA_DIR, H3WB_JSON_DIR, H3WB_TRAIN_JSON

# Google Drive file IDs from the H3WB repo
# Main annotations zip: https://drive.google.com/file/d/1WVscFZcFIxGi_doifFP3GLTsIbU-hjXO
GDRIVE_FILES = {
    "annotations": {
        "id": "1WVscFZcFIxGi_doifFP3GLTsIbU-hjXO",
        "filename": "h3wb_annotations.zip",
        "description": "H3WB JSON annotations (2Dto3D_train.json + others)",
    },
    "test_2d_to_3d": {
        "id": "1xrzfR63pflnw8L9e631xyKe4TwUOOm4k",
        "filename": "2Dto3D_test.zip",
        "description": "H3WB 2D-to-3D test set (10k samples)",
    },
}


def download_gdrive(file_id: str, output_path: Path) -> None:
    """Download a file from Google Drive using gdown."""
    try:
        import gdown
    except ImportError:
        print("ERROR: gdown is required for downloading from Google Drive.")
        print("Install it with: pip install gdown")
        sys.exit(1)

    url = f"https://drive.google.com/uc?id={file_id}"
    print(f"Downloading {output_path.name} from Google Drive...")
    gdown.download(url, str(output_path), quiet=False)


def extract_zip(zip_path: Path, extract_to: Path) -> None:
    """Extract a zip file."""
    import zipfile

    print(f"Extracting {zip_path.name} to {extract_to}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    print(f"  Extracted {len(list(extract_to.rglob('*')))} files.")


def verify_train_json(path: Path) -> bool:
    """Quick verification of the training JSON file."""
    if not path.exists():
        return False
    try:
        with open(path) as f:
            data = json.load(f)
        n_samples = len(data)
        print(f"  Verified: {path.name} contains {n_samples} samples.")
        # Check first sample has expected keys
        first_key = next(iter(data))
        sample = data[first_key]
        assert "keypoints_2d" in sample, "Missing keypoints_2d"
        assert "keypoints_3d" in sample, "Missing keypoints_3d"
        kp2d = sample["keypoints_2d"]
        kp3d = sample["keypoints_3d"]
        print(f"  First sample has {len(kp2d)} 2D joints and {len(kp3d)} 3D joints.")
        return True
    except Exception as e:
        print(f"  Verification failed: {e}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Download H3WB dataset")
    parser.add_argument(
        "--include-test", action="store_true", help="Also download test set"
    )
    parser.add_argument(
        "--skip-extract", action="store_true", help="Skip extraction (keep zip only)"
    )
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    H3WB_JSON_DIR.mkdir(parents=True, exist_ok=True)

    # Download main annotations
    info = GDRIVE_FILES["annotations"]
    zip_path = DATA_DIR / info["filename"]

    if H3WB_TRAIN_JSON.exists():
        print(f"Training JSON already exists at {H3WB_TRAIN_JSON}")
        if verify_train_json(H3WB_TRAIN_JSON):
            print("Skipping download.")
        else:
            print("File appears corrupt, re-downloading...")
            download_gdrive(info["id"], zip_path)
            if not args.skip_extract:
                extract_zip(zip_path, H3WB_JSON_DIR)
    else:
        download_gdrive(info["id"], zip_path)
        if not args.skip_extract:
            extract_zip(zip_path, H3WB_JSON_DIR)

    # Verify
    # The zip may contain the JSON files at the root or in a subdirectory.
    # Search for the expected file.
    if not H3WB_TRAIN_JSON.exists():
        # Try to find it in extracted contents
        candidates = list(DATA_DIR.rglob("2Dto3D_train.json"))
        if candidates:
            found = candidates[0]
            print(f"  Found at {found}, moving to {H3WB_TRAIN_JSON}")
            found.rename(H3WB_TRAIN_JSON)
        else:
            print("WARNING: Could not find 2Dto3D_train.json after extraction.")
            print("You may need to manually extract the zip and place the JSON files.")
            print(f"Expected location: {H3WB_TRAIN_JSON}")

    if H3WB_TRAIN_JSON.exists():
        verify_train_json(H3WB_TRAIN_JSON)

    # Optional test set
    if args.include_test:
        info = GDRIVE_FILES["test_2d_to_3d"]
        zip_path = DATA_DIR / info["filename"]
        download_gdrive(info["id"], zip_path)
        if not args.skip_extract:
            extract_zip(zip_path, H3WB_JSON_DIR)

    print("\nDone! Data directory contents:")
    for p in sorted(DATA_DIR.rglob("*")):
        if p.is_file():
            size_mb = p.stat().st_size / (1024 * 1024)
            print(f"  {p.relative_to(DATA_DIR)} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
