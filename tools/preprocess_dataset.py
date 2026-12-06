"""
CLI tool for batch preprocessing the Google Drive or local Chandrayaan dataset.
Usage:
    python -m tools.preprocess_dataset --input <path> --output <dir>
"""

import argparse
import sys
from pathlib import Path

_current = Path(__file__).resolve().parent
_repo_root = _current.parent.parent
_panjika_root = _current.parent

if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))
if str(_panjika_root) not in sys.path:
    sys.path.insert(0, str(_panjika_root))

try:
    from pipeline.preprocessor import DatasetPreprocessor
except (ModuleNotFoundError, ImportError):
    from ..pipeline.preprocessor import DatasetPreprocessor


def main():
    parser = argparse.ArgumentParser(description="Panjika Batch Dataset Preprocessor")
    parser.add_argument(
        "--input",
        default=r"G:\.shortcut-targets-by-idD6iCRM1ZMoqv40_UDQMlPdOPebiSXBli\chandrayaan_images",
        help="Path to Chandrayaan-2 images root directory",
    )
    parser.add_argument("--output", default="./preprocessed_panjika", help="Directory for output products")
    parser.add_argument("--limit", type=int, default=10, help="Max products per sensor to process")
    args = parser.parse_args()

    preprocessor = DatasetPreprocessor(dataset_root=args.input, output_root=args.output)
    print(f"=== Starting Panjika Preprocessing on {args.input} ===")
    records = preprocessor.scan_and_preprocess_all(max_products_per_sensor=args.limit)
    print(f"Successfully preprocessed {len(records)} products into {args.output}")


if __name__ == "__main__":
    main()
