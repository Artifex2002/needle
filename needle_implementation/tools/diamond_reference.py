"""Fetch or verify pinned DIAMOND reference artifacts; Python standard library only.

Run from any directory:
    python needle_implementation/tools/diamond_reference.py fetch
    python needle_implementation/tools/diamond_reference.py verify

The checkpoint is reference/export input, not a Needle runtime dependency.
This tool never deserializes the upstream .pt checkpoint.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "docs" / "diamond" / "reference.lock.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path, artifact):
    if not path.is_file():
        raise ValueError(f"missing {path}; run fetch first")
    if path.stat().st_size != artifact["size_bytes"]:
        raise ValueError(f"size mismatch: {path}")
    if sha256(path) != artifact["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "verify"))
    parser.add_argument("--cache", type=Path, default=ROOT / ".reference" / "diamond")
    args = parser.parse_args()
    lock = json.loads(LOCK.read_text())
    for artifact in lock["artifacts"]:
        path = args.cache / artifact["cache_path"]
        if args.command == "fetch" and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".part")
            try:
                with urllib.request.urlopen(artifact["url"], timeout=120) as response:
                    with temporary.open("wb") as output:
                        for chunk in iter(lambda: response.read(1024 * 1024), b""):
                            output.write(chunk)
                verify(temporary, artifact)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        verify(path, artifact)
        print(f"verified {artifact['cache_path']}: {artifact['sha256']}")


if __name__ == "__main__":
    main()
