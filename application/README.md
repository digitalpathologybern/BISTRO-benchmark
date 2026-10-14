# application

Reserved, per the repository plan, for the analysis of the in-house colorectal cancer
tissue microarray (CRC TMA) that the manuscript uses as the application case: the
morphology comparison against H and E (hematoxylin and eosin) cell proportions, the
power analysis of the field-of-view drift test and the cell type composition.

Nothing has been moved here yet. The parts of the paper notebooks that read the TMA run
(figure5.ipynb and the power analysis cell of figure_supplementary.ipynb) take the run
folder, the archive and the clinical tables from the environment variables
BISTRO_TMA_RUN, BISTRO_TMA_ZARR, BISTRO_TMA_HE_PROPS and BISTRO_TMA_CLINICAL. No
identifier of the TMA (block, patient, core, slide or file name) is recorded in this
repository, and none may be added: the dataset is patient derived.
