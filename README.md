# Ten Classifiers With and Without PCA for Sonar Mine-versus-Rock Discrimination

Code, data and results for the paper

> S. Alshammari, M. Alazmi, and A. Alshammari, "Ten Classifiers With and Without PCA for Sonar Mine-versus-Rock
> Discrimination on the UCI Benchmark, With a Transfer Check on Real Side-Scan Sonar Images," College of Computer
> Science and Engineering, University of Ha'il.
> Link to the published paper: added on acceptance.

The notebooks reproduce every table and figure of the paper that is computed from data: the UCI Sonar benchmark (208
returns, 60 band energies) and the side-scan sonar objects added in the revision (Santos et al., 2024; 430 objects, 365
of them in the main analysis).

## Layout

```
Sonar-PCA-Ten-Classifiers/
├── README.md
├── requirements.txt
├── LICENSE
├── data/
│   ├── sonar_data.csv          UCI Sonar data: 60 features and a target column (M or R)
│   └── figshare/               empty; README.md says where to download the side-scan images
├── notebooks/                  01 to 06, run in this order
├── results/
│   ├── uci/                    outputs of notebooks 01, 02 and 05 (CSV, plus oof_probs.pkl)
│   └── sidescan/               outputs of notebooks 03 and 04 (CSV)
└── figures/                    fig01 to fig14, numbered as in the paper
```

## Notebooks and what they produce

| Notebook | Tables | Figures | Writes |
|---|---|---|---|
| `01_uci_main_experiments.ipynb` | 1, 2, 3, 5, 7, 8, 9, 10, 13, 14, and the UCI column of 16 | data for 10 to 13 | `results/uci/`: `holdout.csv`, `cv_repeated.csv`, `oof_probs.pkl`, `auc_ap.csv`, `cost_threshold.csv`, `pca_k_sweep.csv`, `blocked_cv.csv`, `cv_nested.csv` |
| `02_uci_review_checks.ipynb` | 6, 11, 12, and the UCI column of 16 | data for 12 | `results/uci/`: `baselines_repeated.csv`, `baselines_nested.csv`, `et_vs_svm.csv`, `et_vs_svm_folds.csv`, `svm_vs_mlp_c5.csv`, `brier.csv`, `runtime.csv`, `models_vs_majority.csv` |
| `03_sidescan_dataset.ipynb` | 4 | data for 7 and 8 | `results/sidescan/`: `all_boxes.csv`, `boxes_grouped.csv`, `sidescan_crops.csv` |
| `04_sidescan_classifiers.ipynb` | 15, the side-scan columns of 11, and the side-scan column of 16 | data for 14 | `results/sidescan/`: `nested*.csv`, `repeated*.csv`, `errors.csv`, `ranking*.csv`, `cost*.csv`, `components.csv`, `by_year.csv`, `comparisons.csv`, `all430_*.csv`, `main_vs_all430.csv`, `holdout.csv`, `runtime.csv` |
| `05_exploratory_nested.ipynb` | A1 (Appendix) | | `results/uci/exploratory_nested.csv` |
| `06_paper_figures.ipynb` | | 1 to 14 | `figures/fig01_…png` to `figures/fig14_…png` |

Figure files: `fig01_sonar_schematic.png`, `fig02_class_means.png`, `fig03_evaluation_protocols.png`,
`fig04_class_characteristics.png`, `fig05_correlation.png`, `fig06_explained_variance.png`,
`fig07_sidescan_preparation.png`, `fig08_sidescan_objects.png`, `fig09_sidescan_class_characteristics.png`,
`fig10_component_sweep.png`, `fig11_precision_recall.png`, `fig12_calibration.png`, `fig13_confusion_holdout.png`,
`fig14_sidescan_pca.png`.

Table 2 is the `classifiers()` function in notebook 01. Table 3 is the `search_grids` dictionary in the same
notebook. Tables 17 and 18 summarize earlier studies on the UCI data and on the side-scan sonar data and are not
computed. Figures 1 and 3 are drawings, made in notebook 06 like the rest.

Every notebook reads only from `data/` and from the `results/` of the notebooks before it. It writes only to
`results/` or `figures/`. All paths are relative to the `notebooks/` folder, and the outputs of a full run are saved in
each notebook.

## How to run

1. Install Python 3.13 and the pinned packages:

   ```
   pip install -r requirements.txt
   ```

2. Download the side-scan sonar images from Figshare (https://doi.org/10.6084/m9.figshare.24574879) and unzip them
   into `data/figshare/` as described in `data/figshare/README.md`. Only notebook 03 and Figures 7 and 8 need them.
   `results/sidescan/sidescan_crops.csv` is included, so notebook 04 runs without the images.

3. Open the notebooks from the `notebooks/` folder and run them in order, 01 to 06 (Run All).

Measured run times on the machine below (01 and 04 were run at the same time and shared the processor; each one
alone runs faster):

| Notebook | Time |
|---|---|
| 01 | about 3.5 hours |
| 02 | about 22 minutes |
| 03 | under 1 minute |
| 04 | about 4 hours |
| 05 | about 42 minutes |
| 06 | under 1 minute |

## Machine and versions

The saved outputs come from one laptop:

- CPU: Intel Core i7-1195G7, 2.90 GHz, 4 cores (8 logical processors)
- RAM: 16 GB (15.8 GB usable)
- OS: Windows 11 Home 25H2, 64-bit
- Python 3.13.15, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, matplotlib 3.11.2, scikit-learn 1.9.1, xgboost 3.2.0

Every randomized model and data splitter has a fixed random seed. With these versions a rerun on the same machine gives the same numbers.
Results of XGBoost and Gradient Boosting can differ slightly from one operating system to another, even with the same
versions. The training and prediction times in `results/uci/runtime.csv` (Table 12) and `results/sidescan/runtime.csv`
belong to this machine and change from run to run. All other numbers in the paper are those of the saved outputs of
this release.

## Notes

Mine is encoded as 0 and Rock (or the non-mine-like object) as 1. Mine recall and false alarm rate are reported with
the mine as the class of interest. The scaler, the PCA, every grid search and every decision threshold are fitted
inside scikit-learn pipelines on training data or training folds only. The side-scan splits keep every group of
near-duplicate images on one side.

## Data

- UCI Sonar: T. Sejnowski and R. P. Gorman, "Connectionist Bench (Sonar, Mines vs. Rocks)," UCI Machine Learning
  Repository, 1988. https://doi.org/10.24432/C5T01Q
- Side-scan sonar: N. Pessanha Santos, R. Moura, G. S. Torgal, V. Lobo, and M. de Castro Neto, "Side-scan sonar imaging
  data of underwater vehicles for mine detection," *Data in Brief*, vol. 53, p. 110132, 2024.
  https://doi.org/10.1016/j.dib.2024.110132. Images on Figshare: https://doi.org/10.6084/m9.figshare.24574879 (CC BY 4.0)

## How to cite

The repository is archived on Zenodo. Release v1.0 is at https://doi.org/10.5281/zenodo.24049973, and every later
release, including this one, is listed on the same Zenodo page with its own DOI.

```
S. Alshammari, M. Alazmi, and A. Alshammari, Sonar-PCA-Ten-Classifiers (code and data), Zenodo, 2026.
https://doi.org/10.5281/zenodo.24049973
```

## License

MIT for the code (see `LICENSE`). The UCI Sonar data and the side-scan images keep the terms of their sources.

## Additional check

`checks/nested_mlp_iterations.py` refits the nested search of the MLP (all outer and inner folds, 4515 fits) and counts the fits that reach the iteration limit of 2000; the output is in `checks/nested_mlp_iterations_output.txt` (0 of 4515). Run it from the `checks/` folder with `python nested_mlp_iterations.py 0` and `python nested_mlp_iterations.py 1` (the two halves of the outer folds).
