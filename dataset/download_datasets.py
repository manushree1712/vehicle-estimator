"""Download public mirrors of the AutoValue car and bike datasets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCES = {
    "cars": (
        "https://raw.githubusercontent.com/AylinManav/car-price-prediction/"
        "d8b7acc3bd9a07a5323d1e41ed4ccfe83eed0086/data/CAR%20DETAILS%20FROM%20CAR%20DEKHO.csv",
        "cars.csv",
        {"sellingprice", "year", "kmdriven"},
    ),
    "bikes": (
        "https://raw.githubusercontent.com/MautKaFarishta/Used_Bike_Price_Prediction/"
        "75c16f7b94cfbf7e286f9a03ef99179facfec05b/Used_Bikes.csv",
        "bikes.csv",
        {"price", "brand", "kmsdriven"},
    ),
}


def _column_key(value: str) -> str:
    return "".join(character for character in value.strip().lower() if character.isalnum())


def download_dataset(name: str, force: bool = False) -> Path:
    """Download a pinned public mirror and verify its CSV headers before saving."""
    url, filename, required_columns = SOURCES[name]
    target = ROOT / filename
    temporary = target.with_suffix(target.suffix + ".download")
    if target.exists() and not force:
        raise FileExistsError(f"{target} already exists. Move it first or rerun with --force.")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "AutoValue-dataset-setup/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)

        with temporary.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            header = next(reader, None)
            if not header:
                raise ValueError(f"{filename} is empty or has no CSV header.")
            actual_columns = {_column_key(column) for column in header}
            missing = required_columns - actual_columns
            if missing:
                raise ValueError(
                    f"Unexpected CSV schema in {filename}; missing columns: "
                    f"{', '.join(sorted(missing))}."
                )
            row_count = sum(1 for _ in reader)
        if row_count == 0:
            raise ValueError(f"{filename} contains no data rows.")

        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        temporary.replace(target)
        print(f"Saved {target} ({row_count:,} rows)")
        print(f"Columns: {', '.join(header)}")
        print(f"SHA-256: {digest}")
        return target
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vehicle", choices=("cars", "bikes", "all"), default="all")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing cars.csv or bikes.csv after a successful download.",
    )
    args = parser.parse_args()
    names = ("cars", "bikes") if args.vehicle == "all" else (args.vehicle,)
    failures = 0
    for name in names:
        try:
            download_dataset(name, force=args.force)
        except (OSError, ValueError, csv.Error) as error:
            failures += 1
            print(f"{name}: download failed: {error}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
