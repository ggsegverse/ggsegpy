#!/usr/bin/env Rscript
# Usage: Rscript scripts/rebuild_atlases.R [out_dir]
# Re-export every atlas bundled with the installed ggseg.formats, and the
# surfaces they are drawn on, so the bundled set never drifts from R's. The
# atlas format lives in ggsegpy-data so the registry and the bundled atlases
# stay identical.
# .github/workflows/atlas-drift.yml runs this into a scratch directory and
# compares it with src/ggsegpy/atlases/data.
source(Sys.getenv(
  "GGSEGPY_EXPORT_FUN",
  "https://raw.githubusercontent.com/ggsegverse/ggsegpy-data/main/scripts/export_fun.R"
))

out_dir <- commandArgs(trailingOnly = TRUE)[1]
if (is.na(out_dir)) out_dir <- "src/ggsegpy/atlases/data"

ns <- asNamespace("ggseg.formats")
for (name in sort(getNamespaceExports(ns))) {
  accessor <- get(name, ns)
  if (!is.function(accessor) || length(formals(accessor)) > 0) next
  atlas <- tryCatch(accessor(), error = function(e) NULL)
  if (ggseg.formats::is_ggseg_atlas(atlas)) export_atlas(atlas, name, out_dir)
}

script_arg <- grep("--file=", commandArgs(), value = TRUE)
if (length(script_arg) == 0) stop("Run with Rscript, not source(): the mesh exporter is located relative to this file.")
source(file.path(dirname(sub("--file=", "", script_arg)), "export_brain_meshes.R"))
export_brain_meshes(out_dir)
