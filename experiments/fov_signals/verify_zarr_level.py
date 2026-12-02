#!/usr/bin/env python
"""Checks every chunk of one zarr array on disk: each chunk must decompress (its own checksum) to the
chunk size the array declares, and, if a member list of the archive is given, every chunk the archive
lists for that array must be on disk.

    python verify_zarr_level.py <array folder with .zarray> [--members <tar listing> --prefix DNA/3/]

Exit code 0 only if every chunk passes. Used on the level of the DAPI archives of the CosMx colorectal
slides that cell_intensity.py reads.
"""
import argparse
import json
import os
import sys

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("array")
    p.add_argument("--members", default="")
    p.add_argument("--prefix", default="")
    args = p.parse_args()
    meta = json.load(open(os.path.join(args.array, ".zarray")))
    if meta.get("filters"):
        sys.exit("filters are not handled")
    import numcodecs
    codec = numcodecs.get_codec(meta["compressor"]) if meta.get("compressor") else None
    expected = int(np.prod(meta["chunks"])) * np.dtype(meta["dtype"]).itemsize
    sep = meta.get("dimension_separator", ".")
    chunks, bad = [], []
    for base, _, files in os.walk(args.array):
        for f in files:
            if f.startswith("."):
                continue
            path = os.path.join(base, f)
            key = os.path.relpath(path, args.array).replace(os.sep, sep)
            chunks.append(key)
            try:
                raw = open(path, "rb").read()
                n = len(codec.decode(raw)) if codec else len(raw)
                if n != expected:
                    bad.append((key, f"{n} bytes, expected {expected}"))
            except Exception as exc:
                bad.append((key, f"{type(exc).__name__}: {exc}"))
    msg = f"{args.array}: {len(chunks)} chunks, {len(bad)} bad"
    missing = []
    if args.members:
        listed = set()
        for line in open(args.members):
            name = line.rstrip("\n").split(" ")[-1]
            if name.startswith(args.prefix) and not name.endswith("/") and "/." not in name:
                listed.add(name[len(args.prefix):].replace("/", sep))
        missing = sorted(listed - set(chunks))
        msg += f"; archive lists {len(listed)} chunks, {len(missing)} not on disk"
    print(msg)
    for key, why in bad[:20]:
        print(f"  BAD {key}: {why}")
    for key in missing[:20]:
        print(f"  MISSING {key}")
    sys.exit(1 if bad or missing else 0)


if __name__ == "__main__":
    main()
