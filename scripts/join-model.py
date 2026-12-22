#!/usr/bin/env python3
"""Reassemble and verify nano transport parts."""
import argparse
import hashlib
import json
from pathlib import Path

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("parts_dir", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    manifest_path = args.parts_dir / "parts-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "nano-transport-parts-v1":
        raise SystemExit("Unsupported parts manifest")
    h = hashlib.sha256()
    total = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as out:
        for item in manifest["parts"]:
            part = args.parts_dir / item["file"]
            if not part.is_file():
                raise SystemExit(f"Missing part: {part.name}")
            data_hash = sha256_file(part)
            if data_hash != item["sha256"]:
                raise SystemExit(f"SHA256 mismatch: {part.name}")
            if part.stat().st_size != item["size"]:
                raise SystemExit(f"Size mismatch: {part.name}")
            with part.open("rb") as src:
                for block in iter(lambda: src.read(8 * 1024 * 1024), b""):
                    out.write(block)
                    h.update(block)
                    total += len(block)
    if total != manifest["size"] or h.hexdigest() != manifest["sha256"]:
        args.output.unlink(missing_ok=True)
        raise SystemExit("Reassembled file failed size/SHA256 verification")
    print(f"Verified {args.output} ({total} bytes)")
    print(f"SHA256 {h.hexdigest()}")

if __name__ == "__main__":
    main()
