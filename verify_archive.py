"""Check the public PE archive against its SHA-256 manifest."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    expected = MANIFEST["files"]
    actual = {
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(ROOT).parts
        and path.name != "MANIFEST.json"
    }
    if actual != set(expected):
        raise SystemExit(f"File set differs: missing={sorted(set(expected)-actual)}, extra={sorted(actual-set(expected))}")
    for name, record in expected.items():
        path = ROOT / name
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise SystemExit(f"Mismatch: {name}")
    print(f"Verified {len(expected)} files, {sum(item['bytes'] for item in expected.values())} bytes")


if __name__ == "__main__":
    main()
