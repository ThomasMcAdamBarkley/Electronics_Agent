"""
download_dataset.py — run OUTSIDE the vault (needs internet) to pull the
stephaniestv/Electronics_Product_Review_With_Sentiment dataset to /data/raw/.

Usage:
    python download_dataset.py --out /path/to/Electronics_Review_RAG/data/raw
"""
import argparse
from pathlib import Path

from datasets import load_dataset


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset → {out_dir}")

    ds = load_dataset(
        "stephaniestv/Electronics_Product_Review_With_Sentiment",
        split="train",
        trust_remote_code=False,
    )

    out_path = out_dir / "electronics_reviews.csv"
    ds.to_csv(str(out_path))
    print(f"Saved {len(ds):,} rows → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default="data/raw",
        help="Output directory for the CSV (default: data/raw)",
    )
    args = parser.parse_args()
    main(Path(args.out))
