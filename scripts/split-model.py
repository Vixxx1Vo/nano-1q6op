#!/usr/bin/env python3
"""Split a model file into transport parts without changing its bytes."""
import argparse
import hashlib
import json
from pathlib import Path

MIB = 1024 * 1024

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * MIB), b""):
            h.update(block)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--chunk-mib", type=int, default=90)
    p.add_argument("--name", default=None)
    args = p.parse_args()
    if not args.source.is_file():
        raise SystemExit(f"Source file not found: {args.source}")
    if args.chunk_mib < 1 or args.chunk_mib > 95:
        raise SystemExit("chunk-mib must be between 1 and 95 MiB")
    args.output.mkdir(parents=True, exist_ok=True)
    chunk_size = args.chunk_mib * MIB
    parts = []
    with args.source.open("rb") as src:
        index = 0
        while True:
            data = src.read(chunk_size)
            if not data:
                break
            name = f"part-{index:03d}.bin"
            target = args.output / name
            target.write_bytes(data)
            parts.append({"file": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            index += 1
    manifest = {
        "format": "nano-transport-parts-v1",
        "model_file": args.name or args.source.name,
        "size": args.source.stat().st_size,
        "sha256": sha256_file(args.source),
        "chunk_size": chunk_size,
        "parts": parts
    }
    (args.output / "parts-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Split {manifest['model_file']} into {len(parts)} parts; total {manifest['size']} bytes")
    print(f"SHA256 {manifest['sha256']}")

if __name__ == "__main__":
    main()
