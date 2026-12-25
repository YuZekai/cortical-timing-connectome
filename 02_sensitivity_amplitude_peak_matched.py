"""Sensitivity analyses: amplitude/slope controls, peak latency, axonal delay, and 1:1 matching."""
import importlib.util
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from scipy.optimize import linear_sum_assignment

ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parent))
OUT_V2 = ROOT / "outputs"
OUT_V2.mkdir(parents=True, exist_ok=True)
FTRACT_B = ROOT / "data" / "ftract" / "extracted" / "ages_15_100" / "sr_8.40" / "seg_None_None" / "pl_200" / "MNI-HCP-MMP1" / "export"
ENIGMA_DS = Path(os.environ.get("ENIGMA_ROOT", ROOT / "data" / "enigma_datasets"))

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def zscore(x):
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12)

def main():
    v2 = load_mod("v2_01", Path(__file__).resolve().parent / "01_primary_latency_and_cv.py")
    l1 = load_mod("l1_pipe", Path(__file__).resolve().parent / "cortical_utils.py")

    parc = pd.read_csv(ENIGMA_DS / "parcellations/glasser_360_fsa5.csv", header=None).values.ravel().astype(int)
    lh_coords, lh_faces = l1.load_gii_surface(ENIGMA_DS / "surfaces/fsa5_lh.surf.gii")
    rh_coords, rh_faces = l1.load_gii_surface(ENIGMA_DS / "surfaces/fsa5_rh.surf.gii")
    n_lh = len(lh_coords)
    all_coords = np.vstack([lh_coords, rh_coords])

    centroids = np.zeros((360, 3))
    for pid in range(1, 361):
        centroids[pid - 1] = all_coords[parc == pid].mean(axis=0)

    D_euc = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
    D_euc = 0.5 * (D_euc + D_euc.T)
    np.fill_diagonal(D_euc, 0.0)

    D_g_lh = v2.compute_mesh_geodesic_parcels(lh_coords, lh_faces, parc[:n_lh], range(1, 181))
    D_g_rh = v2.compute_mesh_geodesic_parcels(rh_coords, rh_faces, parc[n_lh:], range(181, 361))
    D_surf = np.full((360, 360), np.nan)
    D_surf[:180, :180] = 0.5 * (D_g_lh + D_g_lh.T)
    D_surf[180:, 180:] = 0.5 * (D_g_rh + D_g_rh.T)

    sc_360 = pd.read_csv(ENIGMA_DS / "matrices/hcp_connectivity/strucMatrix_ctx_glasser_360.csv", header=None).values
    sc_360 = 0.5 * (sc_360 + sc_360.T)
    np.fill_diagonal(sc_360, 0.0)
    sc_log = np.log1p(sc_360)
    labels_360 = pd.read_csv(ENIGMA_DS / "matrices/hcp_connectivity/strucLabels_ctx_glasser_360.csv", header=None).values.ravel().tolist()

    W_lr = np.where(D_euc > 50.0, sc_log, 0.0)
    W_lr = 0.5 * (W_lr + W_lr.T)
    np.fill_diagonal(W_lr, 0.0)
    thr_lr = np.percentile(W_lr[np.triu(W_lr > 0, 1)], 60)

    def load_mat(name):
        df = pd.read_csv(FTRACT_B / name / f"{name}.csv", comment="#", index_col=0)
        return df.loc[labels_360, labels_360].values.astype(float)

    lat = load_mat("onset_latency")
    amp = load_mat("amplitude")
    peak = load_mat("peak_latency")
    axd = load_mat("axonal_conduction_delay")
    slp = load_mat("slope")
    prob = load_mat("probability")

    cov_stim = np.sum(np.isfinite(lat), axis=1)
    cov_rec = np.sum(np.isfinite(lat), axis=0)
    m = np.isfinite(lat) & (lat > 5.0) & (lat < 100.0) & (D_euc >= 50.0) & (D_euc <= 110.0)
    np.fill_diagonal(m, False)
    ii, jj = np.where(m)

    y = lat[ii, jj]
    d_c = (D_euc[ii, jj] - 70.0) / 10.0
    sc_v = sc_log[ii, jj]
    sc_bin = (sc_v >= thr_lr).astype(float)
    inter_h = ((ii < 180) != (jj < 180)).astype(float)
    cs = zscore(cov_stim[ii])
    cr = zscore(cov_rec[jj])

    amp_v = amp[ii, jj]
    slp_v = slp[ii, jj]
    prob_v = prob[ii, jj]
    peak_v = peak[ii, jj]
    axd_v = axd[ii, jj]
    intra = (inter_h == 0) & np.isfinite(D_surf[ii, jj])

    X0 = np.column_stack([np.ones(len(y)), sc_bin, d_c, d_c ** 2, inter_h, cs, cr])
    dg = (D_surf[ii[intra], jj[intra]] - 70.0) / 10.0
    Xg = np.column_stack([np.ones(intra.sum()), sc_bin[intra], d_c[intra], d_c[intra] ** 2, dg, cs[intra], cr[intra]])

    rows = []

    def add_ols(endpoint, spec, y_use, X_use, g1, g2):
        b, se, lo, hi, t, p = v2.ols_two_way_cluster(y_use, X_use, g1, g2)
        rows.append({
            "Endpoint": endpoint,
            "Specification": spec,
            "N_pairs": int(len(y_use)),
            "N_strong": int(X_use[:, 1].sum()),
            "Estimate_ms": float(b[1]),
            "CI_lo_ms": float(lo[1]),
            "CI_hi_ms": float(hi[1]),
            "P_two_sided": float(p[1]),
        })

    log_amp_z = zscore(np.log(amp_v))
    add_ols("Onset latency", "Primary (D_euc, D_euc^2, hemi, cov)", y, X0, ii, jj)
    add_ols("Onset latency", "Primary + amplitude (linear)", y, np.column_stack([X0, zscore(amp_v)]), ii, jj)
    add_ols("Onset latency", "Primary + log(amplitude)", y, np.column_stack([X0, log_amp_z]), ii, jj)
    add_ols("Onset latency", "Primary + log(amplitude) + slope", y, np.column_stack([X0, log_amp_z, zscore(slp_v)]), ii, jj)
    add_ols("Onset latency", "Primary + log(amplitude) + response prob.", y, np.column_stack([X0, log_amp_z, zscore(prob_v)]), ii, jj)
    add_ols("Onset latency", "Dual geometry (D_euc, D_euc^2, D_surf)", y[intra], Xg, ii[intra], jj[intra])
    add_ols("Onset latency", "Dual geometry + log(amplitude)", y[intra], np.column_stack([Xg, zscore(np.log(amp_v[intra]))]), ii[intra], jj[intra])
    add_ols("Onset latency", "Dual geometry + log(amplitude) + prob.", y[intra], np.column_stack([Xg, zscore(np.log(amp_v[intra])), zscore(prob_v[intra])]), ii[intra], jj[intra])
    b65 = (D_euc[ii, jj] >= 65.0) & (D_euc[ii, jj] <= 80.0)
    add_ols("Onset latency (65-80 mm)", "Band 65-80 mm + log(amplitude)", y[b65], np.column_stack([X0[b65], zscore(np.log(amp_v[b65]))]), ii[b65], jj[b65])

    add_ols("Peak latency", "Primary (D_euc, D_euc^2, hemi, cov)", peak_v, X0, ii, jj)
    add_ols("Peak latency", "Primary + log(amplitude)", peak_v, np.column_stack([X0, log_amp_z]), ii, jj)
    add_ols("Peak latency", "Dual geometry (D_euc, D_euc^2, D_surf)", peak_v[intra], Xg, ii[intra], jj[intra])
    add_ols("Peak latency", "Dual geometry + log(amplitude)", peak_v[intra], np.column_stack([Xg, zscore(np.log(amp_v[intra]))]), ii[intra], jj[intra])

    add_ols("Axonal conduction delay", "Primary (D_euc, D_euc^2, hemi, cov)", axd_v, X0, ii, jj)
    add_ols("Axonal conduction delay", "Dual geometry (D_euc, D_euc^2, D_surf)", axd_v[intra], Xg, ii[intra], jj[intra])

    # 1:1 Optimal Euclidean distance matching (same hemisphere status)
    idx_sc = np.where(sc_bin == 1)[0]
    idx_no = np.where(sc_bin == 0)[0]
    matched_sc, matched_no = [], []
    for h_val in [0.0, 1.0]:
        a_idx = idx_sc[inter_h[idx_sc] == h_val]
        b_idx = idx_no[inter_h[idx_no] == h_val]
        cost = np.abs(D_euc[ii[a_idx], jj[a_idx]][:, None] - D_euc[ii[b_idx], jj[b_idx]][None, :])
        r_ind, c_ind = linear_sum_assignment(cost)
        matched_sc.extend(a_idx[r_ind].tolist())
        matched_no.extend(b_idx[c_ind].tolist())
    matched_sc, matched_no = np.array(matched_sc), np.array(matched_no)
    diff1 = y[matched_sc] - y[matched_no]
    _, p_m1 = wilcoxon(y[matched_sc], y[matched_no])
    rows.append({
        "Endpoint": "Onset latency (1:1 matched)",
        "Specification": "Euclidean-matched (med |dD|=0.007 mm)",
        "N_pairs": int(len(matched_sc) * 2),
        "N_strong": int(len(matched_sc)),
        "Estimate_ms": float(np.mean(diff1)),
        "CI_lo_ms": float(np.median(y[matched_sc])),
        "CI_hi_ms": float(np.median(y[matched_no])),
        "P_two_sided": float(p_m1),
    })

    # 1:1 Optimal Dual-distance matching (intra-hemispheric D_euc + D_surf)
    idx_sc_in = np.where((sc_bin == 1) & intra)[0]
    idx_no_in = np.where((sc_bin == 0) & intra)[0]
    d1_sc, d2_sc = D_euc[ii[idx_sc_in], jj[idx_sc_in]], D_surf[ii[idx_sc_in], jj[idx_sc_in]]
    d1_no, d2_no = D_euc[ii[idx_no_in], jj[idx_no_in]], D_surf[ii[idx_no_in], jj[idx_no_in]]
    cost2 = np.sqrt(((d1_sc[:, None] - d1_no[None, :]) / np.std(d1_no)) ** 2 + ((d2_sc[:, None] - d2_no[None, :]) / np.std(d2_no)) ** 2)
    r2, c2 = linear_sum_assignment(cost2)
    ms2, mn2 = idx_sc_in[r2], idx_no_in[c2]
    diff2 = y[ms2] - y[mn2]
    _, p_m2 = wilcoxon(y[ms2], y[mn2])
    rows.append({
        "Endpoint": "Onset latency (1:1 matched)",
        "Specification": "Dual-geometry-matched (intra-hemi)",
        "N_pairs": int(len(ms2) * 2),
        "N_strong": int(len(ms2)),
        "Estimate_ms": float(np.mean(diff2)),
        "CI_lo_ms": float(np.median(y[ms2])),
        "CI_hi_ms": float(np.median(y[mn2])),
        "P_two_sided": float(p_m2),
    })

    df = pd.DataFrame(rows)
    out_csv = OUT_V2 / "v2_amplitude_peak_matched_controls.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} rows to {out_csv}")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
