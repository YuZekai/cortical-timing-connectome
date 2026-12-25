# Strong long-range connections mark earlier cortical responses beyond surface geometry in humans

Core analysis scripts accompanying the manuscript:

> **Strong long-range connections mark earlier cortical responses beyond surface geometry in humans**  
> Zekai Yu, for the Alzheimer's Disease Neuroimaging Initiative

## Environment

Tested with Python 3.8.6 and:
- `numpy == 1.24.3`
- `scipy == 1.10.1`
- `pandas == 2.0.3`
- `statsmodels == 0.14.1`

## Data Sources and Configuration

All scripts resolve data locations via environment variables (defaulting to `./data/` relative to the repository root):
- `DATA_ROOT`: directory containing `data/ftract/extracted/...`, `data/ftract/7T_conduction/group-matrices/...`, and `data/ds001849_epochs/...`
- `ENIGMA_ROOT`: directory containing ENIGMA Toolbox `datasets/` (`surfaces/fsa5_*.surf.gii`, `parcellations/glasser_360_fsa5.csv`, and `matrices/hcp_connectivity/*`)

Public and approved-access datasets:
1. **F-TRACT intracranial CCEP atlas (`v2112`)**: https://f-tract.eu/ (Zenodo DOI: [10.5281/zenodo.7015415](https://doi.org/10.5281/zenodo.7015415))
2. **HCP Glasser-360 / Desikan-Killiany connectomes and `fsa5` meshes**: [ENIGMA Toolbox](https://enigma-toolbox.readthedocs.io/)
3. **TMS–EEG cohort**: OpenNeuro [ds001849](https://openneuro.org/datasets/ds001849) (Freedberg et al., 2020)
4. **7 T MRI conduction velocity & myelin ($R_1$) group matrices**: Asadi et al. (2026), *Imaging Neuroscience*, DOI: [10.1162/IMAG.a.1479](https://doi.org/10.1162/IMAG.a.1479)
5. **SOOP acute ischemic stroke cohort**: OpenNeuro [ds004889](https://openneuro.org/datasets/ds004889) (Absher et al., 2024)
6. **ADNI regional imaging contrasts**: [Alzheimer's Disease Neuroimaging Initiative](https://adni.loni.usc.edu/)

### TMS–EEG Preprocessing (`ds001849` → `.npz`)

Before running `03_multimodal_validations.py`, raw 30-channel BrainVision recordings from OpenNeuro [ds001849](https://openneuro.org/datasets/ds001849) (`sub-01` through `sub-20`, conditions `dlpfcactive`, `dlpfcsham`, `m1active`, `m1sham`) are epoched from `-100` to `260 ms` around each TMS pulse, linearly interpolated across the `-2` to `12 ms` pulse artifact interval, baseline-corrected (`-100` to `-10 ms`), zero-phase band-pass filtered (`1–45 Hz`, third-order Butterworth), average-referenced, artifact-rejected (excluding epochs reaching `>= 800 uV` from `25 ms` onward; 7,907 epochs retained), downsampled to `1,000 Hz`, and saved as `{sub}_{cond}_epochs.npz` containing arrays `epochs` `(n_epochs, 30, n_times)`, `times_ms`, and `ch_names`.

## Scripts

- `01_primary_latency_and_cv.py` — Two-way cluster-robust onset-latency regressions (Euclidean, quadratic Euclidean, cortical surface geodesic distance, and coverage controls), bilateral Laplace–Beltrami eigenmode projections, and site-grouped 10-fold / split-hemisphere cross-validation.
- `02_sensitivity_amplitude_peak_matched.py` — Amplitude-, slope-, and response-probability-adjusted onset latency, peak latency, DCM axonal conduction delay, and optimal 1:1 distance-matched pair comparisons (Table S10).
- `03_multimodal_validations.py` — Shared distant-electrode TMS–EEG analyses (F4/C3 site proxies, Table 2 & Table S4), 20-target site ranking against resting functional connectivity, and name-aligned 7 T myelin ($R_1$) 10-fold conduction-delay cross-validation.
- `cortical_utils.py` — Self-contained cortical surface-mesh, Laplace–Beltrami eigenmode, and graph-Laplacian utilities.

## Usage

These scripts are shared for peer review and reproducibility verification of the accompanying manuscript. Figure-layout and visualization scripts are available from the corresponding author upon reasonable request. All rights reserved.
