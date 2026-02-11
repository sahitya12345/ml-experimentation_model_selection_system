from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path


DEFAULT_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/data/"
    "Telco-Customer-Churn.csv"
)


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Telco churn dataset.")
    parser.add_argument("--url", default=DEFAULT_URL, help="Dataset URL")
    parser.add_argument("--output", default="data/Telco-Customer-Churn.csv")
    args = parser.parse_args()

    output_path = Path(args.output)
    if output_path.exists():
        checksum = sha256_file(output_path)
        print(f"File already exists: {output_path} (sha256={checksum})")
        return

    print(f"Downloading dataset to {output_path}")
    download(args.url, output_path)
    checksum = sha256_file(output_path)
    print(f"Download complete (sha256={checksum})")


if __name__ == "__main__":
    main()
