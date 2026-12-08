"""Download a BEIR benchmark dataset (default: SciFact, ~2.7 MB) into data/beir/<name>.

Usage:
    python scripts/download_beir.py scifact
    python -m rag_system --data data/beir/scifact eval
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "scifact"
    target = Path("data/beir")
    target.mkdir(parents=True, exist_ok=True)
    url = BASE_URL.format(name=name)
    print(f"Downloading {url}")
    with urllib.request.urlopen(url) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    archive.extractall(target)
    print(f"Extracted to {target / name}")


if __name__ == "__main__":
    main()
