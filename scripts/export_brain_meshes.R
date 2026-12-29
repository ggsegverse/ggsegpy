#!/usr/bin/env Rscript
# Usage: Rscript scripts/export_brain_meshes.R [out_dir]
# Export the shared surfaces ggsegpy draws atlases on, from ggseg.formats
# (fsaverage5 inflated, SUIT cerebellum, HippUnfold hippocampus) and
# ggseg.meshes (fsaverage5 pial, white, semi-inflated). One row per
# surface and hemisphere; "both" is a single mesh. Faces are 0-based.
# scripts/rebuild_atlases.R sources this file and calls export_brain_meshes().

# Faces are rebased to 0. ggseg.meshes declares its base in face_index_base;
# ggseg.formats documents its surfaces (inflated, SUIT, HippUnfold) as 0-based.
mesh_row <- function(mesh, hemi, surface) {
  faces <- as.matrix(mesh$faces)
  base <- attr(mesh, "face_index_base")
  if (is.null(base)) base <- 0L
  faces <- faces - base
  stopifnot(min(faces) >= 0, max(faces) < nrow(mesh$vertices))
  df <- data.frame(hemi = hemi, surface = surface)
  df$vertices_x <- list(mesh$vertices$x)
  df$vertices_y <- list(mesh$vertices$y)
  df$vertices_z <- list(mesh$vertices$z)
  df$faces_i <- list(as.integer(faces[, 1]))
  df$faces_j <- list(as.integer(faces[, 2]))
  df$faces_k <- list(as.integer(faces[, 3]))
  df
}

export_brain_meshes <- function(out_dir) {
  rows <- list()
  for (hemi in c("lh", "rh")) {
    for (surface in c("pial", "white", "semi-inflated")) {
      rows[[length(rows) + 1]] <- mesh_row(
        ggseg.meshes::get_cortical_mesh(hemi, surface), hemi, sub("-", "_", surface)
      )
    }
    rows[[length(rows) + 1]] <- mesh_row(
      ggseg.formats::get_brain_mesh(hemi, "inflated"), hemi, "inflated"
    )
    rows[[length(rows) + 1]] <- mesh_row(
      ggseg.formats::get_hippocampal_mesh(hemi), hemi, "hippunfold"
    )
  }
  rows[[length(rows) + 1]] <- mesh_row(ggseg.formats::get_cerebellar_mesh(), "both", "suit")

  out_file <- file.path(out_dir, "brain_meshes.parquet")
  table <- arrow::arrow_table(do.call(rbind, rows))
  table$metadata$r <- NULL
  arrow::write_parquet(table, out_file, compression = "zstd")
  cat("    Wrote:", out_file, "(", length(rows), "meshes )\n")
}

if (sys.nframe() == 0) {
  out_dir <- commandArgs(trailingOnly = TRUE)[1]
  if (is.na(out_dir)) out_dir <- "src/ggsegpy/atlases/data"
  export_brain_meshes(out_dir)
}
