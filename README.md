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

## Quick Start

```bash
pip install numpy==1.24.3 scipy==1.10.1 pandas==2.0.3 statsmodels==0.14.1

export DATA_ROOT=/path/to/project_root
export ENIGMA_ROOT=/path/to/enigmatoolbox/datasets

python 01_primary_latency_and_cv.py
python 02_sensitivity_amplitude_peak_matched.py
python 03_multimodal_validations.py
```

On Windows PowerShell:
```powershell
$env:DATA_ROOT = "C:\path\to\project_root"
$env:ENIGMA_ROOT = "C:\path\to\enigmatoolbox\datasets"
python 01_primary_latency_and_cv.py
python 02_sensitivity_amplitude_peak_matched.py
python 03_multimodal_validations.py
```

## Data Directory Structure

`DATA_ROOT` defaults to the repository directory and `ENIGMA_ROOT` must point directly to the ENIGMA Toolbox `datasets/` folder:

```text
DATA_ROOT/
└── data/
    ├── ftract/
    │   ├── extracted/
    │   │   ├── ages_15_100/sr_8.40/seg_None_None/pl_200/MNI-HCP-MMP1/export/
    │   │   └── ages_0_15/sr_8.40/seg_None_None/pl_200/MNI-HCP-MMP1/export/
    │   └── 7T_conduction/group-matrices/
    │       ├── region_order.csv
    │       ├── connmat_length.csv
    │       ├── connmat_myelin_r1.csv
    │       └── predicted_delay_dcm10thr_matrix_ctx.csv
    └── ds001849_epochs/
        └── sub-01_dlpfcactive_epochs.npz  (80 files: sub-01..20 x 4 conditions)

ENIGMA_ROOT/  (= .../enigmatoolbox/datasets/)
├── surfaces/
│   ├── fsa5_lh.surf.gii
│   └── fsa5_rh.surf.gii
├── parcellations/
│   └── glasser_360_fsa5.csv
└── matrices/hcp_connectivity/
    ├── strucMatrix_ctx_glasser_360.csv
    ├── funcMatrix_ctx_glasser_360.csv
    ├── strucLabels_ctx_glasser_360.csv
    ├── strucMatrix_ctx.csv
    └── strucLabels_ctx.csv
```

## Data Sources

1. **F-TRACT intracranial CCEP atlas (`v2112`)**: https://f-tract.eu/ (Zenodo DOI: [10.5281/zenodo.7015415](https://doi.org/10.5281/zenodo.7015415))
2. **HCP Glasser-360 / Desikan-Killiany connectomes and `fsa5` meshes**: [ENIGMA Toolbox](https://enigma-toolbox.readthedocs.io/)
3. **TMS–EEG cohort**: OpenNeuro [ds001849](https://openneuro.org/datasets/ds001849) (Freedberg et al., 2020)
4. **7 T MRI conduction velocity & myelin ($R_1$) group matrices**: Asadi et al. (2026), *Imaging Neuroscience*, DOI: [10.1162/IMAG.a.1479](https://doi.org/10.1162/IMAG.a.1479)
5. **SOOP acute ischemic stroke cohort**: OpenNeuro [ds004889](https://openneuro.org/datasets/ds004889) (Absher et al., 2024)
6. **ADNI regional imaging contrasts**: [Alzheimer's Disease Neuroimaging Initiative](https://adni.loni.usc.edu/)

### TMS–EEG Preprocessing (`ds001849` → `.npz`)

Before running `03_multimodal_validations.py`, raw 30-channel BrainVision recordings from OpenNeuro [ds001849](https://openneuro.org/datasets/ds001849) (`sub-01` through `sub-20`, conditions `dlpfcactive`, `dlpfcsham`, `m1active`, `m1sham`) are epoched from `-100` to `260 ms` around each TMS pulse, linearly interpolated across the `-2` to `12 ms` pulse artifact interval, baseline-corrected (`-100` to `-10 ms`), zero-phase band-pass filtered (`1–45 Hz`, third-order Butterworth), average-referenced, artifact-rejected (excluding epochs reaching `>= 800 uV` from `25 ms` onward; 7,907 epochs retained), downsampled to `1,000 Hz`, and saved as `{sub}_{cond}_epochs.npz` containing arrays `epochs` `(n_epochs, 30, n_times)`, `times_ms`, and `ch_names`.

## Scripts and Expected Outputs

- `01_primary_latency_and_cv.py` — Primary two-way cluster-robust onset-latency models (`-3.60 ms` primary, distance-band `-4.95 ms` at 65–80 mm, bilateral 12+12 eigenmode residuals) and site-grouped 10-fold / split-hemisphere cross-validation (`202/317` improved for probability). Writes `outputs/v2_bilateral_hubs_glasser360.csv`, `outputs/v2_nested_oos_benchmark.csv`, and `outputs/twoway_cluster_latency.csv` (Table 1, Table 2, Tables S1 and S3, and the primary 40% threshold specification in Table S2).
- `02_sensitivity_amplitude_peak_matched.py` — Dual-geometry adjustment (`-3.25 ms` for Euclidean + quadratic Euclidean + surface distance), amplitude, slope, and response-probability adjustments (`-3.35 ms`, `-2.98 ms`, `-3.53 ms`), dual geometry plus amplitude adjustment (`-2.68 ms`), peak latency (`-3.79 ms`, `-3.01 ms`), DCM axonal conduction delay (`-2.40 ms`, `-1.86 ms`), and optimal 1:1 distance-matched pair comparisons (`-3.29 ms`, `-2.81 ms`). Writes `outputs/v2_amplitude_peak_matched_controls.csv` (Table 1 dual-geometry row and Table S10).
- `03_multimodal_validations.py` — Shared distant-electrode TMS–EEG analyses (`F4/C3` site proxies, 7 common electrodes: `17/20` at 25–75 ms, `20/20` at 75–150 ms and early beta, contralateral RMS, and distant/local ratio), 20-target site ranking (`P = 0.0121`; `L_25 +0.47`, `L_s32 +0.33`), and name-aligned 7 T myelin ($R_1$) 10-fold delay cross-validation (`0.795 → 0.827`, `48/66`, `P = 1.63e-6`). Prints all summary statistics to stdout (Table 2, Table S4, Figures 2–3).
- `cortical_utils.py` — Self-contained cortical surface-mesh, Laplace–Beltrami eigenmode, and graph-Laplacian utilities.

## Usage

These scripts are shared for peer review and reproducibility verification of the accompanying manuscript. Figure-layout and visualization scripts are available from the corresponding author upon reasonable request. All rights reserved.
