#!/usr/bin/env python3
"""Recover an admitted B2 or C figure and manifest from a saved validation job log."""

import argparse
import base64
import binascii
import hashlib
from pathlib import Path
import re


TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\s+")
BEGIN = re.compile(r"LANDING BEGIN (\S+) SHA-256=([a-f0-9]{64})")


def extract(log, card):
    stem = f"landing_{card}"
    names = [f"{stem}.png", f"{stem}.json"]
    files = {}
    active = None
    admitted = False
    for raw_line in log:
        line = TIMESTAMP.sub("", raw_line.rstrip())
        if line.startswith(("LANDING BEGIN ", "LANDING END ")):
            if not admitted and active and line == f"LANDING END {active}":
                data = base64.b64decode("".join(payload), validate=True)
                if not data or hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"{active}: SHA-256 mismatch or empty payload")
                files[active] = data
                active = None
            else:
                match = BEGIN.fullmatch(line)
                if (admitted or active or not match or len(files) == len(names)
                        or match[1] != names[len(files)]):
                    raise ValueError("unexpected, duplicate or malformed export marker")
                active, digest = match.groups()
                payload = []
        elif line == f"[OK] {stem} admission":
            if admitted or list(files) != names:
                raise ValueError("duplicate admission or incomplete export")
            admitted = True
        elif line.startswith((f"[FAIL] {stem} admission", f"[VOID] {stem} admission")):
            raise ValueError(f"{stem} admission failed or was void")
        elif active:
            payload.append(line)
    if not admitted:
        raise ValueError(f"missing complete export and terminal admission for {stem}")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", choices=("b2", "c"))
    parser.add_argument("log", type=Path, help="saved job or build-and-run step log")
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    try:
        with args.log.open(encoding="utf-8-sig") as log:
            files = extract(log, args.card)
        args.outdir.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            dest = args.outdir / name
            with dest.open("xb") as output:
                output.write(data)
            print(f"Extracted {name} SHA-256={hashlib.sha256(data).hexdigest()}")
    except (OSError, ValueError, binascii.Error) as error:
        parser.exit(1, f"landing export: {error}\n")


if __name__ == "__main__":
    main()
