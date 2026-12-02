# configs

The BISTRO settings of the benchmark runs are not copied into this repository. They are
the files of `sample_configs/` of the BISTRO repository, one configuration per run: the
column `config` of `datasets.csv` names the file of each run and the column
`bistro_commit` the commit of BISTRO the run was made with. The 21 benchmark runs used the
Nextflow profile `full`.

The configurations carry the paths of the site where the runs were made (the input store,
the single-cell reference, the tissue annotation, the work directory, the output folder, the
colour list, the alignment of the hematoxylin and eosin image on the Xenium slides, the per-cell
map of the fields of view on five of them, and the R library folder of the process settings). The input stores of the
public slides (the quality-controlled SpatialData zarr archives that `zarrFile` names) are
not deposited: they are built from the public releases that `datasets.csv` lists (columns
`source_url` and `source_note`), in the format that the README of BISTRO describes. To run
a slide elsewhere, build its store and change those paths in a copy of its configuration.

The in-house TMA (tissue microarray) is not a benchmark run and has no row in
`datasets.csv`.
