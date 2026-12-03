# When is a gamma-ray cutoff enough?

Code and results comparing classical shale-volume (Vsh) estimators with machine learning for sandstone/shale classification on **118 Norwegian North Sea wells** (FORCE 2020 dataset).

**Author:** Oladipo Preserve Oluwadimimu, independent researcher · ORCID [0009-0008-3770-1704](https://orcid.org/0009-0008-3770-1704)
**Preprint:** EarthArXiv, https://doi.org/10.31223/X5FN7N

## Revised analysis (version 2.0.0)

The folder `Revision JAG/` holds the revised analysis that replaces the results below. Changes: gamma-ray endpoints are picked from every valid sample in each well without using labels; cutoffs are fitted on training wells only; classifiers restricted to gamma ray get the same normalised index as the cutoff; 95% intervals come from bootstrapping wells; a Lasso logistic regression baseline is added.

| Method (held-out wells, all samples) | Balanced accuracy (95% interval) |
|---|---|
| Gradient boosting, all logs and depth | 0.888 (0.871 to 0.904) |
| Lasso logistic regression, all logs and depth | 0.853 (0.833 to 0.871) |
| Neutron-density cutoff fitted on training wells | 0.775 (0.743 to 0.806) |
| Linear gamma-ray cutoff fitted on training wells | 0.768 (0.741 to 0.794) |
| Gradient boosting, gamma-ray index only | 0.768 (0.742 to 0.794) |

* With one normalised gamma-ray log, gradient boosting equals a fitted cutoff.
* Larionov and Clavier forms give the same accuracy as the linear index once the cutoff is fitted.
* All logs and depth add +0.120 over the cutoff; Lasso recovers about 70% of that gain.
* Gradient boosting beats the cutoff in 95 of 118 wells.

Run, after the version 1 steps below (`01_load.py` and `02_classical.py`, `03_ml.py` produce the inputs):

```bash
.venv/bin/python -I "Revision JAG/code/10_fair_tests.py"   # cutoffs and classifiers, bootstrap intervals
.venv/bin/python -I "Revision JAG/code/12_lasso.py"        # Lasso baseline
.venv/bin/python -I "Revision JAG/code/13_figures.py"      # figures in Revision JAG/figures_v2
```

Outputs: `Revision JAG/data/*.csv` and `lasso_results.txt`, figures as PDF, TIFF and PNG in `Revision JAG/figures_v2/`.

## Version 1 results (superseded)

Held-out wells, balanced accuracy, sandstone vs shale:

| Method | Balanced accuracy |
|---|---|
| Gradient boosting, all logs | 0.888 |
| Neutron-density, cutoff 0.40 | 0.786 |
| Linear gamma ray, cutoff 0.35 | 0.780 |
| Gradient boosting, gamma ray + depth only | 0.744 |
| Linear gamma ray, cutoff 0.50 | 0.736 |

* Machine learning with all logs beat the best gamma-ray cutoff in 91 of 118 wells.
* With gamma ray alone, machine learning was no better than a cutoff: the gain comes from the extra logs.
* Larionov and Clavier corrections reduced accuracy at every cutoff tested.
* The benefit depends on stratigraphy: largest in the Rogaland and Viking groups, absent in the Hegre and Vestland groups.

## Documentation

* `docs/TUTORIAL.md`: install, a test on a synthetic well, one real well, and the full reproduction
* `docs/USER_GUIDE.md`: inputs, outputs, options, requirements and expected behaviour of every script

Quick test with no downloads:

```bash
.venv/bin/python -I code/example_single_well.py --synthetic
```

Requirements: Python 3.10 or later, packages in `requirements.txt`, about 16 GB RAM and 1 GB disk for the full run. CPU only.

## Reproduce

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# Download into data/ from https://doi.org/10.5281/zenodo.4351156:
#   LAS_files_Force_2020_all_wells_train_test_blind_hidden_final.zip  -> data/force_las.zip
#   NPD_Lithostratigraphy_groups_all_wells.xlsx                       -> data/lithostrat_groups.xlsx
.venv/bin/python -I code/01_load.py        # read 118 LAS files
.venv/bin/python -I code/02_classical.py   # classical Vsh estimators and cutoff sensitivity
.venv/bin/python -I code/03_ml.py          # classifiers, 5-fold cross-validation grouped by well
.venv/bin/python -I code/04_figures.py     # figures and tables
.venv/bin/python -I code/05_groups.py      # results by NPD lithostratigraphic group
.venv/bin/python -I code/06_confidence.py  # high-confidence labels only
```

## Contents

* `code/` analysis scripts, run in order; `code/example_single_well.py` applies the method to any LAS file
* `docs/` user guide and tutorial
* `data/results_*.csv` derived results tables; `data/provenance_wells.csv` list of wells and curves; `data/well_name_map.csv` LAS to NPD well names
* `figures/` figures 1 to 5 (300 dpi)

## Data and licence

Input data: Bormann et al. (2020), FORCE 2020 well log and lithofacies dataset, [doi:10.5281/zenodo.4351156](https://doi.org/10.5281/zenodo.4351156), CC BY 4.0; source logs under the Norwegian Licence for Open Government Data (NLOD) 2.0. Raw data are not redistributed here.

Code: MIT licence. Results tables and figures: CC BY 4.0.

## Use of AI tools

Claude (Anthropic) assisted with writing code and text. The author designed the study, chose the cutoffs and checked all results.
