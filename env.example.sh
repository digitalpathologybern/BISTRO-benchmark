# Template of the BISTRO_* variables: copy to env.local.sh, fill in, source it
#     cp env.example.sh env.local.sh      (env.local.sh is ignored by git)
#     source env.local.sh
# Every BISTRO_* variable that a file of this repository reads is listed here. A line that starts
# with "# export" shows an optional variable with its default: remove the "# " to set another value.
export BISTRO_BENCHMARK_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# BISTRO runs, one folder per run (the run column of datasets.csv names the folders)
export BISTRO_OUTPUT_ROOT="/path/to/nextflow_output"
# The public datasets as the pipeline consumed them (zarr archives, tissue annotations, images)
export BISTRO_DATA_ROOT="/path/to/External-datasets"
# A checkout of the BISTRO repository (https://github.com/digitalpathologybern/BISTRO): the scripts of
# calibration/ and experiments/tma_power import its functions, and experiments/cohort_design_table/build_design_table.py
# and figures/supp_figure_snr.py read its sample_configs/ folder when no other folder is given
export BISTRO_DIR="/path/to/BISTRO"

# Where the aggregated tables and the figure files are written
export BISTRO_TABLES_DIR="$BISTRO_BENCHMARK_REPO/aggregate/output"
export BISTRO_FIGURES_DIR="$BISTRO_BENCHMARK_REPO/figures/output"

# Simulated slides (Figure 2l to 2n, Figure 3f, Supplementary Figs. 7 and 14e): their BISTRO runs, the pickles
# with the results of the batch-effect model, one per simulated archive (*_library_size_stats.pkl, read by the
# power-analysis cell of figures/figure_supplementary.ipynb), and the simulated archives
export BISTRO_SIM_OUTPUT_ROOT="/path/to/simulations/nextflow_output"
export BISTRO_SIM_CHECKPOINT_DIR="/path/to/simulations/checkpoints"
export BISTRO_SIM_ZARR_ROOT="/path/to/Simulations"

# scRNA-seq (single-cell RNA sequencing) statistics written by scrnaseq/ (Figure 3a, 3c, 3e, 3g, 3h,
# Supplementary Figs. 10 and 22), and the pickles with the results of the batch-effect model, one per slide
# (*_library_size_stats.pkl, read by the same notebook cell)
export BISTRO_SCRNASEQ_STATS_DIR="$BISTRO_DATA_ROOT/scRNAseq-comparison/2026-11-11"
export BISTRO_LEGACY_PICKLE_DIR="$BISTRO_DATA_ROOT/Figures-data/figure2V0"

# Inputs of single figure scripts (figures/README.md); an empty one is filled in when its script is run
export BISTRO_HE_ANNOTATION_DIR="HE_Annotations"   # folder, under BISTRO_DATA_ROOT, of the pathologist annotations of the Xenium slides, GeoJSON files (figure notebooks, figures/supp_figure_pairs.py)
export BISTRO_PIPELINE_UTILS=""          # utils/ folder of BISTRO (figures/supp_figure_pairs.py prepare)
export BISTRO_PATHWAY_RATIO_DIR=""       # output of experiments/pathway_random (figures/figure4.py, figures/supp_hvg.py)
export BISTRO_PROXIMITY_CSV=""           # per-patient proximity table of the in-house TMA (tissue microarray) (figures/point_summaries.py)

# The in-house CRC TMA (colorectal cancer tissue microarray: the application part of the
# manuscript, never part of the benchmark). Its run folder, archive and clinical tables are
# deliberately not recorded in this repository: fill them in locally and never commit them.
export BISTRO_TMA_RUN=""
export BISTRO_TMA_ZARR=""
export BISTRO_TMA_HE_PROPS=""
export BISTRO_TMA_CLINICAL=""

# Job scripts (the *.sbatch and *.sh files of calibration/, application/, experiments/ and figures/). The header
# of each script lists its other variables; account, partition and QOS (quality of service) of the scheduler are
# given to sbatch or set as SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS.
# export BISTRO_PYTHON="python"            # interpreter the job scripts call, the one of the Python environment of BISTRO (default: python on PATH)
# export BISTRO_R_MODULES=""               # environment modules that provide R, separated by spaces (default: none, Rscript on PATH): application/tma_glmm_run.sh, experiments/compute_cost/make_subsamples.sbatch
# export BISTRO_CHECKOUT="$BISTRO_DIR"     # checkout of BISTRO that experiments/compute_cost/make_subsamples.sbatch uses (default: BISTRO_DIR)

# Calibration simulations (calibration/README.md)
# export BISTRO_CALIBRATION_OUT="$BISTRO_BENCHMARK_REPO/calibration/out"     # output folder of the scripts of calibration/
# export BISTRO_CALIBRATION_DATA="$BISTRO_BENCHMARK_REPO/calibration/data"   # folder of C6c_tma_fov_patient_sequence.csv, a design file that is not part of the repository

# scRNA-seq comparison (scrnaseq/README.md); its output folder is BISTRO_SCRNASEQ_STATS_DIR, above
# export BISTRO_SCRNA_SCRIPT_DIR="$BISTRO_BENCHMARK_REPO/scrnaseq"                # folder of comparison_qc.R and datasets.csv (default: the folder of process_dataset.R)
# export BISTRO_SCRNA_MANIFEST="$BISTRO_BENCHMARK_REPO/scrnaseq/datasets.csv"     # manifest that process_dataset.R reads (default: datasets.csv of that folder)
# export BISTRO_SCRNA_PREVIOUS_STATS=""    # folder of <dataset>_logcounts_stats.csv files to compare with (default: none); when set, process_dataset.R writes the largest differences between their per-gene means and variances and its own to qc/<dataset>_previous_scale.csv
