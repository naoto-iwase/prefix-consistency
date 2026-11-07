#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Download Zenodo raw records and extract them for the generation converters.

Usage:
    uv run utils/prepare_raw_data.py gpt-oss-120b
    uv run utils/prepare_raw_data.py --all
    uv run utils/prepare_raw_data.py --list
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from urllib.request import urlopen

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO.parent / "raw-data"
RECORDS = {
    "gpt-oss-120b": "23968946",
    "gpt-oss-20b-markers": "23968954",
    "gpt-oss-20b": "23968956",
    "gpt-oss-20b-tau-sensitivity": "23968958",
    "nemotron2-9b": "23968960",
    "nemotron3-30b": "23968965",
}


def download_record(name: str, output: Path) -> None:
    with urlopen(f"https://zenodo.org/api/records/{RECORDS[name]}", timeout=60) as response:
        metadata = json.load(response)
    cache = CACHE / name
    cache.mkdir(parents=True, exist_ok=True)
    for entry in metadata["files"]:
        target = cache / entry["key"]
        if not target.exists():
            print(f"Downloading {target.name} ({entry['size']} bytes)", flush=True)
            partial = target.with_name(target.name + ".part")
            with urlopen(entry["links"]["self"], timeout=60) as response, partial.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            with partial.open("rb") as stream:
                checksum = "md5:" + hashlib.file_digest(stream, "md5").hexdigest()
            if partial.stat().st_size != entry["size"] or checksum != entry["checksum"]:
                partial.unlink()
                raise ValueError(f"Download checksum or size mismatch: {target.name}")
            partial.replace(target)
        if target.name.endswith(".tar.gz"):
            print(f"Extracting {target.name} -> {output}", flush=True)
            with tarfile.open(target, "r:gz") as archive:
                # Each archive has its own root manifest; keep it with the archive.
                manifest = archive.extractfile("MANIFEST.json")
                if manifest is None:
                    raise ValueError(f"Missing manifest: {target.name}")
                with manifest, target.with_suffix(".manifest.json").open("wb") as stream:
                    shutil.copyfileobj(manifest, stream)
                archive.extractall(output, members=(m for m in archive if m.name != "MANIFEST.json"),
                                   filter="data")
    print(f"Done: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="*", metavar="RECORD")
    parser.add_argument("--all", action="store_true", help="download all six records")
    parser.add_argument("--list", action="store_true", help="list available records")
    parser.add_argument("--output", type=Path, default=REPO / "generation",
                        help="parent directory for extracted experiments")
    args = parser.parse_args()
    if args.list:
        for name, record_id in RECORDS.items():
            print(f"{name}\thttps://doi.org/10.5281/zenodo.{record_id}")
    else:
        if args.all and args.records:
            parser.error("use named records or --all, not both")
        names = list(RECORDS) if args.all else args.records
        if not names:
            parser.print_help()
        for name in names:
            if name not in RECORDS:
                parser.error(f"unknown record {name!r}; use --list")
        for name in names:
            download_record(name, args.output)
