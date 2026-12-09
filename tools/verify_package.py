"""Verify the shipped SHA-256 manifest using only the Python standard library."""
import argparse
import hashlib
from pathlib import Path

def verify(root):
    root = root.resolve()
    manifest = root / "SHA256SUMS.txt"
    failures, checked = [], 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Unsafe manifest path: {relative}")
        if not path.is_file():
            failures.append(relative + " (missing)")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failures.append(relative + " (changed)")
        checked += 1
    if failures:
        raise SystemExit("Verification failed:\n" + "\n".join(failures))
    print(f"Verified {checked} files.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    verify(parser.parse_args().root)
