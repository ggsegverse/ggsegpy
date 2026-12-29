"""Copy the package logo into the docs project before rendering.

Quarto will not copy a resource that lives outside the project directory: it
rewrites the path but leaves the file behind, so the deployed navbar logo
404s. Keeping man/figures/logo.png as the single source and copying it in at
render time avoids committing the same binary twice.
"""

from pathlib import Path
from shutil import copyfile

docs = Path(__file__).resolve().parent.parent
src = docs.parent / "man" / "figures" / "logo.png"
dst = docs / "logo.png"

if not src.exists():
    raise SystemExit(f"logo not found: {src}")
copyfile(src, dst)
print(f"copied {src.name} -> {dst.relative_to(docs.parent)}")
