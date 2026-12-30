# Strong long-range connections mark earlier cortical responses beyond surface geometry in humans

[![bioRxiv preprint](https://img.shields.io/badge/bioRxiv-Preprint-B42636)](https://www.biorxiv.org/content/10.64898/2026.12.25.776788v1)
[![DOI 10.64898/2026.12.25.776788](https://img.shields.io/badge/DOI-10.64898%2F2026.12.25.776788-2367A1)](https://doi.org/10.64898/2026.12.25.776788)
[![Python 3.8.6](https://img.shields.io/badge/Python-3.8.6-3776AB?logo=python&logoColor=white)](#1-set-up-python)
[![Cite with BibTeX](https://img.shields.io/badge/Cite-BibTeX-087F68)](citation.bib)
[![CodeMeta 3.0](https://img.shields.io/badge/CodeMeta-3.0-7452A3)](codemeta.json)

Do strongly connected cortical regions respond earlier, even when they are the same distance apart? These Python scripts test that question using the F-TRACT atlas of cortico-cortical evoked potentials (CCEPs), structural connectivity and cortical surface geometry. They also evaluate predictions at held-out stimulation sites and compare the results with TMS–EEG and 7 T MRI analyses.

**[Read the bioRxiv preprint](https://www.biorxiv.org/content/10.64898/2026.12.25.776788v1)** · [DOI](https://doi.org/10.64898/2026.12.25.776788) · [BibTeX](citation.bib) · [Run the analyses](#run-the-analyses) · [Check the results](#check-the-results)

## Citation

Zekai Yu, for the Alzheimer's Disease Neuroimaging Initiative. **Strong long-range connections mark earlier cortical responses beyond surface geometry in humans.** *bioRxiv*, preprint, version 1, 30 December 2026. [10.64898/2026.12.25.776788](https://doi.org/10.64898/2026.12.25.776788)

Please cite the preprint when using these analyses. To identify the code you ran, include the [repository URL](https://github.com/YuZekai/cortical-timing-connectome) and the commit from `git rev-parse HEAD`. [CITATION.cff](CITATION.cff) gives the preferred citation and [codemeta.json](codemeta.json) describes the software.

## Choose an analysis

| Script | Inputs | Analysis and output |
| --- | --- | --- |
| [01 · Primary analysis](01_primary_latency_and_cv.py) | Both F-TRACT age groups and ENIGMA Glasser-360 data | Estimates onset latency with two-way clustered standard errors, computes bilateral eigenmodes and tests predictions by hemisphere and by site. Writes three CSVs. |
| [02 · Sensitivity analyses](02_sensitivity_amplitude_peak_matched.py) | F-TRACT `ages_15_100` and ENIGMA Glasser-360 data | Tests distance and signal adjustments, peak latency, modeled axonal delay and 1:1 matching. Writes one CSV. |
| [03 · Multimodal validation](03_multimodal_validations.py) | Preprocessed TMS–EEG epochs, F-TRACT `ages_15_100` probabilities, ENIGMA data and 7 T matrices | Compares stimulation sites at shared distant electrodes, ranks sites for 20 targets and tests delay predictions. Prints results to the terminal. |

Keep all four Python files together. The scripts share [cortical_utils.py](cortical_utils.py), and script 02 imports functions from script 01. Each script reads its own inputs, so you can run it without generating the other scripts’ outputs. The repository contains analysis code only. Obtain the data separately.

## Run the analyses

### 1. Set up Python

The study environment used **Python 3.8.6**. From the repository root, install the packages imported by these scripts in an isolated environment.

```bash
python -m pip install numpy==1.24.3 scipy==1.10.1 pandas==2.0.3
```

The original environment also included `statsmodels==0.14.1`. Script 01 implements the two-way cluster estimator directly, so the scripts run without that package.

### 2. Set the data paths

`DATA_ROOT` is the directory **containing** `data/`. It defaults to the directory containing the scripts. `ENIGMA_ROOT` points directly to the ENIGMA Toolbox `datasets/` directory and defaults to `DATA_ROOT/data/enigma_datasets/`. Skip the settings below if you use both defaults.

**Bash or zsh**

```bash
export DATA_ROOT="/path/to/project"
export ENIGMA_ROOT="/path/to/enigmatoolbox/datasets"
```

**PowerShell**

```powershell
$env:DATA_ROOT = "C:\path\to\project"
$env:ENIGMA_ROOT = "C:\path\to\enigmatoolbox\datasets"
```

### 3. Run the script you need

Prepare the [input files](#input-files) first. For the main latency estimate, run only the first command.

```bash
python 01_primary_latency_and_cv.py
python 02_sensitivity_amplitude_peak_matched.py
python 03_multimodal_validations.py
```

Scripts 01 and 02 create `DATA_ROOT/outputs/` and overwrite files with the same names. To save the console report from script 03, run `python 03_multimodal_validations.py > multimodal_results.txt`.

## Input files

### F-TRACT atlas

Download the [F-TRACT atlas, release v2112](https://doi.org/10.5281/zenodo.7015415). Preserve the row and column labels that match the ENIGMA Glasser-360 labels. The scripts look for each export under the following path, with `<age_group>` replaced by the directory name in the table.

```text
DATA_ROOT/data/ftract/extracted/<age_group>/sr_8.40/seg_None_None/pl_200/MNI-HCP-MMP1/export/
```

| Script | Age group | Required measures |
| --- | --- | --- |
| 01 | Both `ages_15_100` and `ages_0_15` | `probability`, `onset_latency`, `euclidian_distance` |
| 02 | `ages_15_100` | `probability`, `onset_latency`, `amplitude`, `slope`, `peak_latency`, `axonal_conduction_delay` |
| 03 | `ages_15_100` | `probability` |

Each measure has the form `export/<measure>/<measure>.csv`. Keep the spelling `euclidian_distance/euclidian_distance.csv` exactly as shown. Script 01 reads this file for both age groups and computes the modeled Euclidean distances from parcel centroids.

### ENIGMA Toolbox

Use the [ENIGMA Toolbox datasets](https://github.com/MICA-MNI/ENIGMA/tree/master/enigmatoolbox/datasets). Scripts 01 and 02 need both surfaces, the parcellation and the two structural Glasser-360 files. Script 03 uses all files below, including the functional connectivity matrix and the Desikan–Killiany structural data.

```text
ENIGMA_ROOT/
├── surfaces/
│   ├── fsa5_lh.surf.gii
│   └── fsa5_rh.surf.gii
├── parcellations/
│   └── glasser_360_fsa5.csv
└── matrices/hcp_connectivity/
    ├── strucMatrix_ctx_glasser_360.csv
    ├── strucLabels_ctx_glasser_360.csv
    ├── funcMatrix_ctx_glasser_360.csv
    ├── strucMatrix_ctx.csv
    └── strucLabels_ctx.csv
```

**If you see a `log1p` warning in scripts 01 or 02**, check the ENIGMA revision. In [revision 4f4ff06](https://github.com/MICA-MNI/ENIGMA/blob/4f4ff060aed4ce66e181988116385d5a21b47cd8/enigmatoolbox/datasets/matrices/hcp_connectivity/strucMatrix_ctx_glasser_360.csv), the weight for `L_d23ab` and `R_31pd` is −1.7536 in both directions. The transformation returns NaN for that pair. Its centroid distance is about 17.3 mm, outside the primary 50–110 mm band. For whole-profile prediction, check whether either direction has an observed F-TRACT value.

### TMS–EEG epochs for script 03

Prepare 80 files from [OpenNeuro ds001849](https://openneuro.org/datasets/ds001849) (Freedberg et al., 2020). The repository does not include the raw-to-epoch preprocessing script. The study used these steps on 30-channel BrainVision recordings.

1. Extract epochs from −100 to 260 ms around each TMS pulse. Linearly interpolate the pulse artifact from −2 to 12 ms.
2. Apply baseline correction from −100 to −10 ms, a zero-phase 1–45 Hz third-order Butterworth band-pass filter and average referencing.
3. Reject epochs reaching 800 µV or more from 25 ms onward. The study retained 7,907 epochs. Downsample to 1,000 Hz.

Save each file as `DATA_ROOT/data/ds001849_epochs/<subject>_<condition>_epochs.npz`, for example `sub-01_dlpfcactive_epochs.npz`. Use subjects `sub-01` through `sub-20` and conditions `dlpfcactive`, `dlpfcsham`, `m1active` and `m1sham`.

Each archive must contain `epochs` in µV with shape `(n_epochs, 30, n_times)`, `times_ms` with length `n_times` and `ch_names` with 30 names matching `POS_1020` in script 03. Use the same channel order and time grid for every file.

### 7 T MRI matrices for script 03

Extract `group-matrices.zip` from the [7 T group data](https://doi.org/10.5281/zenodo.23954112) accompanying [Asadi et al. (2026)](https://doi.org/10.1162/IMAG.a.1479). Keep the original region order. Script 03 aligns the cortical regions to ENIGMA labels by name.

```text
DATA_ROOT/data/ftract/7T_conduction/group-matrices/
├── region_order.csv
├── connmat_length.csv
├── connmat_myelin_r1.csv
└── predicted_delay_dcm10thr_matrix_ctx.csv
```

The broader study also used the [SOOP stroke cohort](https://openneuro.org/datasets/ds004889) and [ADNI](https://adni.loni.usc.edu/) regional imaging contrasts. The three scripts here do not read those data.

## Check the results

These are reference values from the preprint. A negative latency coefficient means that strongly connected targets responded earlier.

| Output | What to check |
| --- | --- |
| `twoway_cluster_latency.csv` | In `Adult_Glasser360_Primary`, look for 3,984 directed pairs at 50–110 mm and `Bin_Beta_ms` of −3.60 ms. The 65–80 mm estimate is −4.95 ms. |
| `v2_nested_oos_benchmark.csv` | For `CCEP_Probability` and `10Fold_SiteGrouped_Nested`, the first number in `WTL_DistSC` counts sites that improved when structural connectivity was added (202 of 317). |
| `v2_bilateral_hubs_glasser360.csv` | Compare per-region geometric fits using 6 or 12 eigenmodes per hemisphere and the residual contribution of long-range connectivity. |
| `v2_amplitude_peak_matched_controls.csv` | For onset latency, the `Dual geometry (D_euc, D_euc^2, D_surf)` row gives −3.25 ms in `Estimate_ms`. This within-hemisphere model includes squared Euclidean distance. |
| Script 03 console report | At shared distant electrodes, DLPFC responses exceeded M1 responses in 17/20 participants at 25–75 ms and 20/20 at 75–150 ms. Site ranking and 7 T cross-validation follow. |

**Reading the two matched rows in script 02.** For `Onset latency (1:1 matched)`, `Estimate_ms` is the mean paired difference. The fields `CI_lo_ms` and `CI_hi_ms` hold the median latencies of the strong and comparison groups, respectively. Only the regression rows use those fields for confidence limits.

<details>
<summary>Additional checks by preprint table and figure</summary>

- **Script 01** covers Tables 1, 2, S1 and S3 and the primary 40% threshold in Table S2.
- **Script 02** covers the dual-geometry row of Table 1 and Table S10. Reported onset estimates include −3.35, −2.98 and −3.53 ms for the amplitude, slope and response-probability sensitivity analyses, and −2.68 ms for dual geometry with amplitude adjustment. The peak latency estimates are −3.79 and −3.01 ms, the modeled axonal delay estimates are −2.40 and −1.86 ms, and the matched differences are −3.29 and −2.81 ms.
- **Script 03** provides numerical checks for Tables 2 and S4 and Figures 2–3. Using F4 and C3 as site proxies gives seven shared distant electrodes. The 20-target comparison gives *P* = 0.0121, with differences of +0.47 for `L_25` and +0.33 for `L_s32`. Adding structural connectivity and R₁ to tract length raises the median 7 T delay correlation from 0.795 to 0.827 (48 of 66 sites improved, *P* = 1.63 × 10⁻⁶).

</details>

## Usage

These scripts are shared for peer review and reproducibility verification of the accompanying preprint. Figure-layout and visualization scripts are available from the corresponding author upon reasonable request. All rights reserved.
