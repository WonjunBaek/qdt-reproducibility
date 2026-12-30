"""Validate the files in SHA256SUMS with the Python standard library."""
from hashlib import sha256
from pathlib import Path
import re


def main():
    root = Path(__file__).resolve().parents[1]
    seen = set()
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9./_-]+)", line)
        if not match:
            raise SystemExit("Malformed manifest entry")
        digest, name = match.groups()
        path = (root / name).resolve()
        if path in seen or not path.is_relative_to(root):
            raise SystemExit("Duplicate or invalid manifest entry")
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit("Missing or modified file: "+name)
        seen.add(path)
    if not seen:
        raise SystemExit("Empty manifest")
    print(f"All {len(seen)} listed files match SHA256SUMS.")


if __name__ == "__main__":
    main()
