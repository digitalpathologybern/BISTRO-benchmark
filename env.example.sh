# Template of the roots: copy to env.local.sh, fill in, source it
#     cp env.example.sh env.local.sh      (env.local.sh is ignored by git)
#     source env.local.sh
export BISTRO_BENCHMARK_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# BISTRO runs, one folder per run (the run column of datasets.csv names the folders)
export BISTRO_OUTPUT_ROOT="/path/to/nextflow_output"
# The public datasets as the pipeline consumed them (zarr archives, tissue annotations, images)
export BISTRO_DATA_ROOT="/path/to/External-datasets"

# Where the aggregated tables and the figure files are written
export BISTRO_TABLES_DIR="$BISTRO_BENCHMARK_REPO/aggregate/output"
export BISTRO_FIGURES_DIR="$BISTRO_BENCHMARK_REPO/figures/output"

# Simulation study (Figure 2 L to N, Figure 3F, Supplementary Figure 7, power analysis)
export BISTRO_SIM_OUTPUT_ROOT="/path/to/simulations/nextflow_output"
export BISTRO_SIM_CHECKPOINT_DIR="/path/to/simulations/checkpoints"
export BISTRO_SIM_ZARR_ROOT="/path/to/Simulations"

# scRNA-seq (single-cell RNA sequencing) reference statistics (Figure 3E, 3G, 3H) and the
# legacy batch-effect pickles (power analysis)
export BISTRO_SCRNASEQ_STATS_DIR="$BISTRO_DATA_ROOT/Simulations/parameterbank-sc"
export BISTRO_LEGACY_PICKLE_DIR="$BISTRO_DATA_ROOT/Figures-data/figure2V0"

# The in-house CRC TMA (colorectal cancer tissue microarray: the application part of the
# manuscript, never part of the benchmark). Its run folder, archive and clinical tables are
# deliberately not recorded in this repository: fill them in locally and never commit them.
export BISTRO_TMA_RUN=""
export BISTRO_TMA_ZARR=""
export BISTRO_TMA_HE_PROPS=""
export BISTRO_TMA_CLINICAL=""
