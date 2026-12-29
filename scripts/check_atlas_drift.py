#!/usr/bin/env python3
"""Compare a fresh ggseg.formats export with the bundled atlas tables.

Usage: check_atlas_drift.py <fresh_export_dir> [bundled_dir]
Exits 1 and lists every file that is missing on either side or whose
content differs, brain_meshes.parquet included.
"""

import sys
from pathlib import Path

import pyarrow.parquet as pq

BUNDLED = Path(__file__).resolve().parent.parent / "src/ggsegpy/atlases/data"
EXPORTED = {".parquet"}


def same_content(a: Path, b: Path) -> bool:
    left, right = pq.read_table(a), pq.read_table(b)
    return left.equals(right) and ggseg_metadata(left) == ggseg_metadata(right)


def ggseg_metadata(table) -> dict:
    """Only the keys this project writes; R's arrow may add writer-specific ones."""
    return {
        k: v
        for k, v in (table.schema.metadata or {}).items()
        if k.startswith(b"ggseg.")
    }


def drift(fresh: Path, bundled: Path = BUNDLED) -> list[str]:
    fresh_names = {p.name for p in fresh.iterdir() if p.suffix in EXPORTED}
    bundled_names = {p.name for p in bundled.iterdir() if p.suffix in EXPORTED}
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
