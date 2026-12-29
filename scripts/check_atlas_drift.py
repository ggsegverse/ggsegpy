#!/usr/bin/env python3
"""Compare a fresh ggseg.formats export with the bundled atlas tables.

Usage: check_atlas_drift.py <fresh_export_dir> [bundled_dir]
Exits 1 and lists every file that is missing on either side or whose
content differs. brain_meshes.parquet is not an atlas and is skipped.
"""

import sys
from pathlib import Path

import pyarrow.parquet as pq

BUNDLED = Path(__file__).resolve().parent.parent / "src/ggsegpy/atlases/data"
NOT_ATLAS = {"brain_meshes.parquet", ".gitkeep"}


def same_content(a: Path, b: Path) -> bool:
    if a.suffix == ".parquet":
        return pq.read_table(a).equals(pq.read_table(b))
    return a.read_bytes() == b.read_bytes()


def drift(fresh: Path, bundled: Path = BUNDLED) -> list[str]:
    fresh_names = {p.name for p in fresh.iterdir()} - NOT_ATLAS
    bundled_names = {p.name for p in bundled.iterdir()} - NOT_ATLAS
    problems = [
        f"{n}: ggseg.formats ships it, ggsegpy does not"
        for n in fresh_names - bundled_names
    ]
    problems += [
        f"{n}: ggsegpy ships it, ggseg.formats does not"
        for n in bundled_names - fresh_names
    ]
    problems += [
        f"{n}: content differs"
        for n in fresh_names & bundled_names
        if not same_content(fresh / n, bundled / n)
    ]
    return sorted(problems)


if __name__ == "__main__":
    problems = drift(Path(sys.argv[1]), *(Path(p) for p in sys.argv[2:3]))
    print("\n".join(problems) or "Bundled atlases match ggseg.formats")
    if problems:
        print("Run: Rscript scripts/rebuild_atlases.R", file=sys.stderr)
    sys.exit(bool(problems))
