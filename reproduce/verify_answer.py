import argparse
import hashlib
from pathlib import Path

EXPECTED_SHA256 = "53eacb9a7e132d1932077ea3065cc4566832bce993c89aec32559f585975fd6b"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answer", type=Path, help="Path to the generated answer.csv")
    args = parser.parse_args()
    with args.answer.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    print(f"SHA-256: {actual}")
    if actual != EXPECTED_SHA256:
        parser.exit(1, f"Expected: {EXPECTED_SHA256}\n")
    print("The CSV is byte-for-byte identical to run 29.")


if __name__ == "__main__":
    main()
