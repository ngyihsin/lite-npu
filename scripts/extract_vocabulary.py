#!/usr/bin/env python3
"""Writes a GGUF file with only the tokenizer of another one.

The input may be just the first megabytes of a model file, as long as they hold all of its metadata.
"""

import argparse
import pathlib
import struct
import sys

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STRING, ARRAY = 8, 9


class Reader:
    def __init__(self, data: bytes):
        self.data, self.at = data, 0

    def take(self, size: int) -> bytes:
        if size > len(self.data) - self.at:
            sys.exit("the input ends before its metadata does")
        self.at += size
        return self.data[self.at - size:self.at]

    def number(self, code: str) -> int:
        return struct.unpack("<" + code, self.take(struct.calcsize("<" + code)))[0]

    def skip(self, kind: int) -> None:
        if kind == STRING:
            self.take(self.number("Q"))
        elif kind == ARRAY:
            inner, count = self.number("I"), self.number("Q")
            if inner in SIZES:
                self.take(SIZES[inner] * count)
            else:
                for _ in range(count):
                    self.skip(inner)
        elif kind in SIZES:
            self.take(SIZES[kind])
        else:
            sys.exit(f"unknown type {kind}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    args = parser.parse_args()

    reader = Reader(args.input.read_bytes())
    if reader.take(4) != b"GGUF" or reader.number("I") not in (2, 3):
        sys.exit("not a GGUF file of version 2 or 3")
    reader.number("Q")  # tensors
    kept = []
    for _ in range(reader.number("Q")):
        start = reader.at
        key = reader.take(reader.number("Q")).decode()
        reader.skip(reader.number("I"))
        if key.startswith("tokenizer.") or key in ("general.architecture", "general.name"):
            kept.append(reader.data[start:reader.at])
    args.output.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kept)) + b"".join(kept))
    return 0


if __name__ == "__main__":
    sys.exit(main())
