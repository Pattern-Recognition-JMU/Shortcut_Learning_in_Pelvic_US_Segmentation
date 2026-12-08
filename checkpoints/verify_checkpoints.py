from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CHECKSUM_FILE = ROOT / "SHA256SUMS"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    checked = 0
    missing: list[str] = []
    mismatched: list[str] = []

    for raw_line in CHECKSUM_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        expected, relative = line.split(maxsplit=1)
        relative = relative.removeprefix("*").removeprefix("./")
        path = ROOT / Path(relative)

        if not path.is_file():
            missing.append(relative)
            continue

        checked += 1
        if sha256(path).lower() != expected.lower():
            mismatched.append(relative)

    print(f"Checkpoints verified: {checked}")
    print(f"Missing checkpoints: {len(missing)}")
    print(f"Hash mismatches: {len(mismatched)}")

    for relative in missing:
        print(f"MISSING: {relative}")
    for relative in mismatched:
        print(f"MISMATCH: {relative}")

    if missing or mismatched:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

