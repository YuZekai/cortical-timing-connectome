"""Multimodal validation analyses: TMS-EEG (F4/C3), 20-target site ranking, and 7T R1 conduction delay CV."""
import importlib.util
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.stats import pearsonr, spearmanr, wilcoxon

ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parent))
EPOCH_DIR = ROOT / "data" / "ds001849_epochs"
FTRACT_B = ROOT / "data" / "ftract" / "extracted" / "ages_15_100" / "sr_8.40" / "seg_None_None" / "pl_200" / "MNI-HCP-MMP1" / "export"
DATA_7T = ROOT / "data" / "ftract" / "7T_conduction" / "group-matrices"
ENIGMA_DS = Path(os.environ.get("ENIGMA_ROOT", ROOT / "data" / "enigma_datasets"))

POS_1020 = {
    "FP1": (-0.31, 0.95), "FP2": (0.31, 0.95),
    "F7": (-0.81, 0.59), "F3": (-0.40, 0.55), "FZ": (0.00, 0.58), "F4": (0.40, 0.55), "F8": (0.81, 0.59),
    "FC5": (-0.68, 0.28), "FC1": (-0.25, 0.30), "FC2": (0.25, 0.30), "FC6": (0.68, 0.28),
    "T7": (-0.98, 0.00), "C3": (-0.48, 0.00), "CZ": (0.00, 0.00), "C4": (0.48, 0.00), "T8": (0.98, 0.00),
    "CP5": (-0.68, -0.28), "CP1": (-0.25, -0.30), "CP2": (0.25, -0.30), "CP6": (0.68, -0.28),
    "TP9": (-0.95, -0.35), "TP10": (0.95, -0.35),
    "P7": (-0.81, -0.59), "P3": (-0.40, -0.55), "PZ": (0.00, -0.58), "P4": (0.40, -0.55), "P8": (0.81, -0.59),
    "O1": (-0.31, -0.95), "O2": (0.31, -0.95), "IZ": (0.00, -0.98),
}


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run_tmseeg():
    subs = [f"sub-{i:02d}" for i in range(1, 21)]
    net_dl, net_m1 = [], []
    times, ch_names = None, None
    for sub in subs:
        d_da = np.load(EPOCH_DIR / f"{sub}_dlpfcactive_epochs.npz", allow_pickle=True)
        d_ds = np.load(EPOCH_DIR / f"{sub}_dlpfcsham_epochs.npz", allow_pickle=True)
        d_ma = np.load(EPOCH_DIR / f"{sub}_m1active_epochs.npz", allow_pickle=True)
        d_ms = np.load(EPOCH_DIR / f"{sub}_m1sham_epochs.npz", allow_pickle=True)
        times = d_da["times_ms"]
        ch_names = [str(c).upper() for c in d_da["ch_names"]]
        net_dl.append(d_da["epochs"].mean(axis=0) - d_ds["epochs"].mean(axis=0))
        net_m1.append(d_ma["epochs"].mean(axis=0) - d_ms["epochs"].mean(axis=0))
    net_dl, net_m1 = np.array(net_dl), np.array(net_m1)
    pts = np.array([POS_1020[c] for c in ch_names])

    d_dl = np.linalg.norm(pts - np.array(POS_1020["F4"])[None, :], axis=1)
    d_m1 = np.linalg.norm(pts - np.array(POS_1020["C3"])[None, :], axis=1)
    shared_far = (d_dl > 0.85) & (d_m1 > 0.85)
    near_dl, near_m1 = d_dl < 0.65, d_m1 < 0.65
    win_early = (times >= 25.0) & (times <= 75.0)

    def rms_mask(arr, ch_m, t_m):
        return np.sqrt(np.mean(arr[:, ch_m, :][:, :, t_m] ** 2, axis=(1, 2)))

    print(f"[1/3] TMS-EEG (N=20, shared distant channels={int(shared_far.sum())}: {[ch_names[i] for i in np.where(shared_far)[0]]})")
    for lbl, t_m in [
        ("Early 25-75 ms", win_early),
        ("Middle 75-150 ms", (times > 75.0) & (times <= 150.0)),
        ("Late 150-240 ms", (times > 150.0) & (times <= 240.0)),
    ]:
        a, b = rms_mask(net_dl, shared_far, t_m), rms_mask(net_m1, shared_far, t_m)
        print(f"  {lbl:18s}: DLPFC={np.median(a):.2f} vs M1={np.median(b):.2f} uV ({int((a > b).sum())}/20, P={wilcoxon(a, b).pvalue:.2e})")

    for bn, flo, fhi in [("Theta 4-7 Hz", 4, 7), ("Alpha 8-12 Hz", 8, 12), ("Beta 13-30 Hz", 13, 30), ("Gamma 30-45 Hz", 30, 45)]:
        bf, af = butter(3, [flo / 500.0, fhi / 500.0], btype="band")
        dl_f, m1_f = filtfilt(bf, af, net_dl, axis=2), filtfilt(bf, af, net_m1, axis=2)
        a, b = rms_mask(dl_f, shared_far, win_early), rms_mask(m1_f, shared_far, win_early)
        print(f"  {bn:18s}: DLPFC={np.median(a):.2f} vs M1={np.median(b):.2f} uV ({int((a > b).sum())}/20, P={wilcoxon(a, b).pvalue:.2e})")

    c_dl = rms_mask(net_dl, pts[:, 0] < -0.15, win_early)
    c_m1 = rms_mask(net_m1, pts[:, 0] > 0.15, win_early)
    print(f"  Contralateral RMS : DLPFC(LH)={np.median(c_dl):.2f} vs M1(RH)={np.median(c_m1):.2f} uV ({int((c_dl > c_m1).sum())}/20, P={wilcoxon(c_dl, c_m1).pvalue:.2e})")

    rat_dl = rms_mask(net_dl, shared_far, win_early) / rms_mask(net_dl, near_dl, win_early)
    rat_m1 = rms_mask(net_m1, shared_far, win_early) / rms_mask(net_m1, near_m1, win_early)
    print(f"  Shared/local ratio: DLPFC={np.median(rat_dl):.2f} vs M1={np.median(rat_m1):.2f} ({int((rat_dl > rat_m1).sum())}/20, P={wilcoxon(rat_dl, rat_m1).pvalue:.4f})")


def run_target_ranking():
    l1 = load_mod("cortical_utils", Path(__file__).resolve().parent / "cortical_utils.py")
    parc = pd.read_csv(ENIGMA_DS / "parcellations/glasser_360_fsa5.csv", header=None).values.ravel().astype(int)
    lh_coords, _ = l1.load_gii_surface(ENIGMA_DS / "surfaces/fsa5_lh.surf.gii")
    rh_coords, _ = l1.load_gii_surface(ENIGMA_DS / "surfaces/fsa5_rh.surf.gii")
    all_coords = np.vstack([lh_coords, rh_coords])
    centroids = np.array([all_coords[parc == pid].mean(axis=0) for pid in range(1, 361)])
    D_euc = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
    D_euc = 0.5 * (D_euc + D_euc.T)
    np.fill_diagonal(D_euc, 0.0)

    sc_360 = pd.read_csv(ENIGMA_DS / "matrices/hcp_connectivity/strucMatrix_ctx_glasser_360.csv", header=None).values
    sc_360 = 0.5 * (sc_360 + sc_360.T)
    np.fill_diagonal(sc_360, 0.0)
    fc_360 = pd.read_csv(ENIGMA_DS / "matrices/hcp_connectivity/funcMatrix_ctx_glasser_360.csv", header=None).values
    fc_abs = np.abs(0.5 * (fc_360 + fc_360.T))
    np.fill_diagonal(fc_abs, 0.0)
    labels_360 = pd.read_csv(ENIGMA_DS / "matrices/hcp_connectivity/strucLabels_ctx_glasser_360.csv", header=None).values.ravel().tolist()

    prob_df = pd.read_csv(FTRACT_B / "probability" / "probability.csv", comment="#", index_col=0).loc[labels_360, labels_360]
    prob = prob_df.values.astype(float)

    W_lr = np.where(D_euc > 50.0, sc_360, 0.0)
    W_lr = 0.5 * (W_lr + W_lr.T)
    np.fill_diagonal(W_lr, 0.0)
    W_geo = np.exp(-(D_euc ** 2) / (2.0 * 18.0 ** 2))
    np.fill_diagonal(W_geo, 0.0)
    L_geo, L_lr = l1.norm_laplacian(W_geo), l1.norm_laplacian(np.log1p(W_lr))
    G_cpl = np.linalg.inv(np.eye(360) + 2.5 * (0.70 * L_geo + 0.30 * L_lr))

    targets = [
        "L_25", "R_25", "L_s32", "R_s32", "L_a24", "R_a24", "L_p24", "R_p24", "L_a32pr", "R_a32pr",
        "L_d32", "R_d32", "L_a24pr", "R_a24pr", "L_AVI", "R_AVI", "L_AAIC", "R_AAIC", "L_MI", "R_MI",
    ]
    r_cpl, r_fc = [], []
    print("\n[2/3] 20-Target Site Ranking (Fixed 0.70/0.30 Model vs. |FC|)")
    for t in targets:
        ti = labels_360.index(t)
        m = np.isfinite(prob[:, ti])
        m[ti] = False
        if m.sum() < 25:
            continue
        rc = spearmanr(G_cpl[m, ti], prob[m, ti])[0]
        rf = spearmanr(fc_abs[m, ti], prob[m, ti])[0]
        r_cpl.append(rc)
        r_fc.append(rf)
        if t in {"L_25", "L_s32"}:
            print(f"  {t:6s} (n={int(m.sum()):2d}): model={rc:.3f}, |FC|={rf:.3f}, diff={rc - rf:+.2f}")
    r_cpl, r_fc = np.array(r_cpl), np.array(r_fc)
    print(f"  All {len(r_cpl)} targets: median model={np.median(r_cpl):.3f} vs |FC|={np.median(r_fc):.3f}, P={wilcoxon(r_cpl, r_fc).pvalue:.4f}")


def run_7t_cv():
    ro83 = pd.read_csv(DATA_7T / "region_order.csv", header=None).iloc[:, 0].astype(str).tolist()
    ctx_idx = [i for i, r in enumerate(ro83) if r.startswith("ctx-")]
    dk_names = [("L_" if r.startswith("ctx-lh-") else "R_") + r.split("-", 2)[2] for r in ro83 if r.startswith("ctx-")]
    en_names68 = pd.read_csv(ENIGMA_DS / "matrices/hcp_connectivity/strucLabels_ctx.csv", header=None).values.ravel().tolist()
    en_map68 = [en_names68.index(nm) for nm in dk_names]

    delay_7t = pd.read_csv(DATA_7T / "predicted_delay_dcm10thr_matrix_ctx.csv", header=None).values.astype(float)
    len_7t = pd.read_csv(DATA_7T / "connmat_length.csv", header=None).values.astype(float)[np.ix_(ctx_idx, ctx_idx)]
    r1_7t = pd.read_csv(DATA_7T / "connmat_myelin_r1.csv", header=None).values.astype(float)[np.ix_(ctx_idx, ctx_idx)]
    sc_dk68 = pd.read_csv(ENIGMA_DS / "matrices/hcp_connectivity/strucMatrix_ctx.csv", header=None).values.astype(float)[np.ix_(en_map68, en_map68)]
    sc_7t = np.log1p(0.5 * (sc_dk68 + sc_dk68.T))
    np.fill_diagonal(sc_7t, 0.0)

    valid = [s for s in range(68) if (np.isfinite(delay_7t[s]) & (delay_7t[s] > 0) & np.isfinite(len_7t[s]) & (len_7t[s] > 0)).sum() >= 10]
    folds = np.array_split(np.random.default_rng(77).permutation(valid), 10)
    med_r1 = float(np.nanmedian(r1_7t[r1_7t > 0]))
    r_base, r_full = [], []
    for kf in range(10):
        te = set(folds[kf].tolist())
        tr = [s for s in valid if s not in te]
        Xb_tr, Xf_tr, y_tr = [], [], []
        for s in tr:
            m = np.isfinite(delay_7t[s]) & (delay_7t[s] > 0) & np.isfinite(len_7t[s]) & (len_7t[s] > 0)
            m[s] = False
            for t in te:
                m[t] = False
            r1_v = np.where(np.isfinite(r1_7t[s, m]) & (r1_7t[s, m] > 0), r1_7t[s, m], med_r1)
            Xb_tr.append(np.column_stack([np.ones(m.sum()), len_7t[s, m]]))
            Xf_tr.append(np.column_stack([np.ones(m.sum()), len_7t[s, m], sc_7t[s, m], r1_v]))
            y_tr.append(delay_7t[s, m])
        Xb_tr, Xf_tr, y_tr = np.vstack(Xb_tr), np.vstack(Xf_tr), np.concatenate(y_tr)
        bb = np.linalg.lstsq(Xb_tr, y_tr, rcond=None)[0]
        bf = np.linalg.lstsq(Xf_tr, y_tr, rcond=None)[0]
        for s in sorted(te):
            m = np.isfinite(delay_7t[s]) & (delay_7t[s] > 0) & np.isfinite(len_7t[s]) & (len_7t[s] > 0)
            m[s] = False
            if m.sum() < 10:
                continue
            r1_v = np.where(np.isfinite(r1_7t[s, m]) & (r1_7t[s, m] > 0), r1_7t[s, m], med_r1)
            pb = np.column_stack([np.ones(m.sum()), len_7t[s, m]]) @ bb
            pf = np.column_stack([np.ones(m.sum()), len_7t[s, m], sc_7t[s, m], r1_v]) @ bf
            r_base.append(pearsonr(delay_7t[s, m], pb)[0])
            r_full.append(pearsonr(delay_7t[s, m], pf)[0])
    r_base, r_full = np.array(r_base), np.array(r_full)
    print(f"\n[3/3] 7T MRI Delay 10-Fold CV (N={len(r_base)}, name-aligned, reverse-edge excluded)")
    print(f"  Length={np.median(r_base):.3f} -> Length+SC+R1={np.median(r_full):.3f} (improved={int((r_full > r_base).sum())}/{len(r_base)}, P={wilcoxon(r_full, r_base).pvalue:.2e})")


if __name__ == "__main__":
    run_tmseeg()
    run_target_ranking()
    run_7t_cv()
