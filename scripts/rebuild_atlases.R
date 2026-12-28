#!/usr/bin/env Rscript
# Usage: Rscript scripts/rebuild_atlases.R
# Re-export the bundled dk/aseg/tracula atlases from the installed
# ggseg.formats. The format lives in ggsegpy-data so the registry and
# the bundled atlases stay identical.
source(Sys.getenv("GGSEGPY_EXPORT_FUN", "https://raw.githubusercontent.com/ggsegverse/ggsegpy-data/main/scripts/export_fun.R"))

out_dir <- "src/ggsegpy/atlases/data"
export_atlas(ggseg.formats::dk(), "dk", out_dir)
export_atlas(ggseg.formats::aseg(), "aseg", out_dir)
export_atlas(ggseg.formats::tracula(), "tracula", out_dir)
