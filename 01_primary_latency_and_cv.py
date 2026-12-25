"""Primary onset-latency regressions, bilateral eigenmode projections, and cross-validation."""
import importlib.util
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, wilcoxon, norm
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist

ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parent))
OUT_V2 = ROOT / "outputs"
OUT_V2.mkdir(parents=True, exist_ok=True)
FTRACT_ROOT = ROOT / "data" / "ftract" / "extracted"
ENIGMA_DS = Path(os.environ.get("ENIGMA_ROOT", ROOT / "data" / "enigma_datasets"))

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def ols_two_way_cluster(y, X, g1, g2):
    """
    Exact Cameron-Gelbach-Miller (2011) two-way cluster-robust OLS standard errors:
      V_2way = V(g1) + V(g2) - V(g1 x g2)
    with small-sample finite-cluster correction.
    """
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    u = y - X @ beta
    S = X * u[:, None]  # n x k score matrix

    def cluster_meat(g):
        uniq = np.unique(g)
        G = len(uniq)
        M = np.zeros((k, k))
        for ug in uniq:
            sg = S[g == ug].sum(axis=0)
            M += np.outer(sg, sg)
        scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
        return scale * M

    # Pair cluster (unique unordered/ordered (g1, g2) -> each observation is 1 pair here)
    g12 = g1.astype(np.int64) * 100000 + g2.astype(np.int64)
    M_2way = cluster_meat(g1) + cluster_meat(g2) - cluster_meat(g12)
    V = XtX_inv @ M_2way @ XtX_inv
    # Ensure positive semi-definite diagonal
    se = np.sqrt(np.maximum(np.diag(V), 1e-12))
    tval = beta / se
    pval = 2.0 * (1.0 - norm.cdf(np.abs(tval)))
    ci_lo = beta - 1.96 * se
    ci_hi = beta + 1.96 * se
    return beta, se, ci_lo, ci_hi, tval, pval

def compute_mesh_geodesic_parcels(coords, faces, parc_hemi, parcel_ids):
    """Exact Dijkstra surface geodesic distance between parcel centroid vertices on a hemisphere mesh."""
    nv = len(coords)
    edges_i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    edges_j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    w = np.linalg.norm(coords[edges_i] - coords[edges_j], axis=1)
    G = csr_matrix((w, (edges_i, edges_j)), shape=(nv, nv))
    # Representative vertex closest to each parcel centroid
    rep_v = []
    for pid in parcel_ids:
        idx = np.where(parc_hemi == pid)[0]
        if len(idx) == 0:
            rep_v.append(0)
        else:
            c = coords[idx].mean(axis=0)
            rep_v.append(int(idx[np.argmin(np.linalg.norm(coords[idx] - c, axis=1))]))
    D = dijkstra(G, directed=False, indices=rep_v)
    return D[:, rep_v]

def ridge_predict(X_tr, y_tr, X_te, lam=1.0):
    """Standardized ridge regression (intercept unpenalized)."""
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0) + 1e-12
    Xs_tr = (X_tr - mu) / sd
    Xs_te = (X_te - mu) / sd
    Xb_tr = np.column_stack([np.ones(len(y_tr)), Xs_tr])
    Xb_te = np.column_stack([np.ones(len(X_te)), Xs_te])
    P = np.diag([0.0] + [lam] * X_tr.shape[1])
    b = np.linalg.pinv(Xb_tr.T @ Xb_tr + P) @ (Xb_tr.T @ y_tr)
    return Xb_te @ b

def eval_per_seed_corr(Y_true, Y_pred, test_seeds):
    """Per-seed Pearson r on valid off-diagonal targets."""
    rs = []
    for s in test_seeds:
        yt, yp = Y_true[s], Y_pred[s]
        m = np.isfinite(yt) & np.isfinite(yp)
        m[s] = False
        if m.sum() >= 15 and np.std(yt[m]) > 1e-9 and np.std(yp[m]) > 1e-9:
            rs.append(pearsonr(yt[m], yp[m])[0])
        else:
            rs.append(np.nan)
    return np.array(rs)

def paired_summary(r_base, r_new):
    ok = np.isfinite(r_base) & np.isfinite(r_new)
    rb, rn = r_base[ok], r_new[ok]
    diff = rn - rb
    w, t, l = int(np.sum(diff > 1e-12)), int(np.sum(np.abs(diff) <= 1e-12)), int(np.sum(diff < -1e-12))
    p = float(wilcoxon(rn, rb).pvalue) if np.any(np.abs(diff) > 1e-12) else 1.0
    return {
        "n": int(ok.sum()), "med_base": float(np.median(rb)), "med_new": float(np.median(rn)),
        "med_diff": float(np.median(diff)), "mean_diff": float(np.mean(diff)),
        "win": w, "tie": t, "loss": l, "p_two_sided": p,
    }

def main():
    print("  Primary latency and cross-validation analyses", flush=True)
    l1 = load_mod("l1_pipe", Path(__file__).resolve().parent / "cortical_utils.py")

    # 1. Load fsa5 cortical mesh, Glasser-360 parcellation, and HCP SC/FC
    parc = pd.read_csv(ENIGMA_DS / "parcellations/glasser_360_fsa5.csv", header=None).values.ravel().astype(int)
    lh_coords, lh_faces = l1.load_gii_surface(ENIGMA_DS / "surfaces/fsa5_lh.surf.gii")
    rh_coords, rh_faces = l1.load_gii_surface(ENIGMA_DS / "surfaces/fsa5_rh.surf.gii")
    n_lh = len(lh_coords)
    all_coords = np.vstack([lh_coords, rh_coords])

    print("[1/5] Computing bilateral LBO eigenmodes (12+12 & 6+6) and pure symmetric distances...", flush=True)
    ev_lh, _ = l1.compute_hemi_lbo(lh_coords, lh_faces, n_modes=15)
    ev_rh, _ = l1.compute_hemi_lbo(rh_coords, rh_faces, n_modes=15)

    # Bilateral geometric eigenmodes: 12 LH + 12 RH = 24 cols; and 6 LH + 6 RH = 12 cols
    psi_24_v = np.zeros((len(all_coords), 24))
    psi_24_v[:n_lh, :12] = ev_lh[:, 1:13]
    psi_24_v[n_lh:, 12:24] = ev_rh[:, 1:13]
    psi_12sym_v = np.zeros((len(all_coords), 12))
    psi_12sym_v[:n_lh, :6] = ev_lh[:, 1:7]
    psi_12sym_v[n_lh:, 6:12] = ev_rh[:, 1:7]

    centroids = np.zeros((360, 3))
    psi_24 = np.zeros((360, 24))
    psi_12sym = np.zeros((360, 12))
    for pid in range(1, 361):
        m = parc == pid
        centroids[pid - 1] = all_coords[m].mean(axis=0)
        psi_24[pid - 1] = psi_24_v[m].mean(axis=0)
        psi_12sym[pid - 1] = psi_12sym_v[m].mean(axis=0)

    D_euc = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
    D_euc = 0.5 * (D_euc + D_euc.T)
    np.fill_diagonal(D_euc, 0.0)

    # Pure symmetric Surface Geodesic distance (intra-hemispheric exact Dijkstra)
    D_g_lh = compute_mesh_geodesic_parcels(lh_coords, lh_faces, parc[:n_lh], range(1, 181))
    D_g_rh = compute_mesh_geodesic_parcels(rh_coords, rh_faces, parc[n_lh:], range(181, 361))
    D_surf = np.full((360, 360), np.nan)
    D_surf[:180, :180] = 0.5 * (D_g_lh + D_g_lh.T)
    D_surf[180:, 180:] = 0.5 * (D_g_rh + D_g_rh.T)

    sc_360 = pd.read_csv(ENIGMA_DS / "matrices/hcp_connectivity/strucMatrix_ctx_glasser_360.csv", header=None).values
    sc_360 = 0.5 * (sc_360 + sc_360.T)
    np.fill_diagonal(sc_360, 0.0)
    sc_log = np.log1p(sc_360)
    labels_360 = pd.read_csv(ENIGMA_DS / "matrices/hcp_connectivity/strucLabels_ctx_glasser_360.csv", header=None).values.ravel().tolist()

    def load_ftract_atlas(tag, atlas_dir, labels_ref=None):
        b = FTRACT_ROOT / tag / "sr_8.40" / "seg_None_None" / "pl_200" / atlas_dir / "export"
        p_df = pd.read_csv(b / "probability" / "probability.csv", comment="#", index_col=0)
        l_df = pd.read_csv(b / "onset_latency" / "onset_latency.csv", comment="#", index_col=0)
        e_df = pd.read_csv(b / "euclidian_distance" / "euclidian_distance.csv", comment="#", index_col=0)
        if labels_ref is not None:
            p_df = p_df.loc[labels_ref, labels_ref]
            l_df = l_df.loc[labels_ref, labels_ref]
            e_df = e_df.loc[labels_ref, labels_ref]
        return p_df.values.astype(float), l_df.values.astype(float), e_df.values.astype(float), list(p_df.index)

    prob_ad, lat_ad, _, _ = load_ftract_atlas("ages_15_100", "MNI-HCP-MMP1", labels_360)
    prob_ped, lat_ped, _, _ = load_ftract_atlas("ages_0_15", "MNI-HCP-MMP1", labels_360)

    # -----------------------------------------------------------------------
    # [2/5] BILATERAL EIGENMODE FIX: RECOMPUTE RESIDUALS, HUBS & SPIN-TEST
    # -----------------------------------------------------------------------
    print("\n[2/5] Recomputing bilateral 12+12 & 6+6 geometric residuals and hubs...", flush=True)
    W_lr = np.where(D_euc > 50.0, sc_log, 0.0)
    W_lr = 0.5 * (W_lr + W_lr.T)
    np.fill_diagonal(W_lr, 0.0)
    L_lr = l1.norm_laplacian(W_lr)
    evals_lr, evecs_lr = np.linalg.eigh(L_lr)
    psi_lr = evecs_lr[:, 1:13]  # 12 non-trivial long-range white-matter eigenmodes

    # Rewired Maslov-Sneppen nulls (degree-preserving edge swaps)
    def rewire_ms(W, rng, n_swaps_factor=6):
        n = W.shape[0]
        iu, ju = np.where(np.triu(W > 0, 1))
        w_vals = W[iu, ju].copy()
        edges = list(zip(iu.tolist(), ju.tolist()))
        edge_set = set(edges)
        m_e = len(edges)
        if m_e < 4:
            return W.copy()
        for _ in range(m_e * n_swaps_factor):
            i1, i2 = rng.integers(0, m_e, size=2)
            if i1 == i2:
                continue
            a, b = edges[i1]
            c, d = edges[i2]
            if len({a, b, c, d}) < 4:
                continue
            e1 = (min(a, d), max(a, d))
            e2 = (min(c, b), max(c, b))
            if e1 in edge_set or e2 in edge_set:
                continue
            edge_set.remove((a, b)); edge_set.remove((c, d))
            edge_set.add(e1); edge_set.add(e2)
            edges[i1] = e1; edges[i2] = e2
        Wr = np.zeros_like(W)
        for (u, v), wv in zip(edges, w_vals):
            Wr[u, v] = wv; Wr[v, u] = wv
        return Wr

    rng = np.random.default_rng(2026)
    null_psis = []
    for _ in range(30):
        W_rew = rewire_ms(W_lr, rng=rng)
        _, ev_r = np.linalg.eigh(l1.norm_laplacian(W_rew))
        null_psis.append(ev_r[:, 1:13])

    hub_rows = []
    for s in range(360):
        obs = np.isfinite(prob_ad[s])
        obs[s] = False
        if obs.sum() < 35:
            continue
        y = prob_ad[s, obs]
        r2_g24, yh24 = l1.r2_subspace(psi_24[obs], y)
        r2_g12s, _ = l1.r2_subspace(psi_12sym[obs], y)
        r2_g12old, _ = l1.r2_subspace(psi_24[obs, :12], y)
        res24 = y - yh24
        r2_lr_res, _ = l1.r2_subspace(psi_lr[obs], res24)
        null_r2s = [l1.r2_subspace(np_i[obs], res24)[0] for np_i in null_psis]
        delta_lr = r2_lr_res - float(np.mean(null_r2s))
        p_rew = (np.sum(np.array(null_r2s) >= r2_lr_res) + 1.0) / (len(null_r2s) + 1.0)
        hub_rows.append({
            "region": labels_360[s], "idx": s, "hemi": "LH" if s < 180 else "RH",
            "n_obs": int(obs.sum()), "r2_geo_old12_0": r2_g12old,
            "r2_geo_sym6_6": r2_g12s, "r2_geo_sym12_12": r2_g24,
            "r2_lr_res_bilat": r2_lr_res, "delta_lr_bilat": delta_lr, "p_rew": p_rew,
        })
    df_hubs = pd.DataFrame(hub_rows)
    df_hubs.to_csv(OUT_V2 / "v2_bilateral_hubs_glasser360.csv", index=False)

    lh_m = df_hubs["hemi"] == "LH"
    rh_m = df_hubs["hemi"] == "RH"
    print(f"  Buggy 12+0 median R2_geo: LH={df_hubs.loc[lh_m, 'r2_geo_old12_0'].median():.3f} vs RH={df_hubs.loc[rh_m, 'r2_geo_old12_0'].median():.3f}", flush=True)
    print(f"  Fixed  6+6 median R2_geo: LH={df_hubs.loc[lh_m, 'r2_geo_sym6_6'].median():.3f} vs RH={df_hubs.loc[rh_m, 'r2_geo_sym6_6'].median():.3f}", flush=True)
    print(f"  Fixed 12+12 median R2_geo: LH={df_hubs.loc[lh_m, 'r2_geo_sym12_12'].median():.3f} vs RH={df_hubs.loc[rh_m, 'r2_geo_sym12_12'].median():.3f}", flush=True)
    top10 = df_hubs.sort_values("delta_lr_bilat", ascending=False).head(10)
    print("  Top 10 Corrected Bilateral Shortcut Hubs:", top10["region"].tolist(), flush=True)
    r_dl = df_hubs.sort_values("delta_lr_bilat", ascending=False).reset_index(drop=True)
    dl_rank = int(r_dl.index[r_dl["region"] == "L_a9-46v"][0]) + 1 if "L_a9-46v" in r_dl["region"].values else -1
    print(f"  L_a9-46v rank after bilateral fix: #{dl_rank} / {len(df_hubs)}", flush=True)

    # -----------------------------------------------------------------------
    # -----------------------------------------------------------------------
    print("\n[3/5] Strict Nested OOS CV vs. Strong Baselines (Pure Symmetric Distance)...", flush=True)
    sigmas = [18.0, 28.0, 40.0, 56.0]
    alphas = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50]
    lambdas_exp = [15.0, 25.0, 40.0, 60.0, 90.0]

    # Precompute symmetric coupled PDE matrices K(sigma, alpha) = exp(-2.5 * ((1-a) L_geo + a L_lr))
    from scipy.linalg import expm
    pde_cache = {}
    for sig in sigmas:
        Wg = np.exp(-(D_euc ** 2) / (2.0 * sig ** 2))
        np.fill_diagonal(Wg, 0.0)
        Lg = l1.norm_laplacian(Wg)
        for a in alphas:
            K = expm(-2.5 * ((1.0 - a) * Lg + a * L_lr))
            pde_cache[(sig, a)] = K

    def run_oos_benchmark(Y_target, target_name, invert_dist=False):
        """
        Split-Hemisphere OOS CV (LH->RH and RH->LH) + 10-Fold Site-Grouped CV.
        invert_dist=False for Probability (higher near 0), True for Latency (higher further away).
        """
        sign_d = 1.0 if invert_dist else -1.0
        valid_seeds = [s for s in range(360) if (np.isfinite(Y_target[s]).sum() - int(np.isfinite(Y_target[s, s]))) >= 25]
        lh_seeds = [s for s in valid_seeds if s < 180]
        rh_seeds = [s for s in valid_seeds if s >= 180]

        splits = [
            ("SplitHemi_LH_to_RH", lh_seeds, rh_seeds),
            ("SplitHemi_RH_to_LH", rh_seeds, lh_seeds),
        ]
        # Also 10-fold site-grouped CV across all valid_seeds
        rng_cv = np.random.default_rng(101)
        perm_s = rng_cv.permutation(valid_seeds)
        folds = np.array_split(perm_s, 10)

        rows_bench = []
        for sp_name, tr_s, te_s in splits:
            # 1. Pure Negative/Positive Euclidean Distance
            pred_d = sign_d * D_euc
            r_d = eval_per_seed_corr(Y_target, pred_d, te_s)

            # 2. Tuned Exponential Distance Decay exp(-D_euc / lam) (tuned ONLY on tr_s)
            best_lam, best_r_lam = lambdas_exp[0], -9.0
            for lam in lambdas_exp:
                P_e = -sign_d * np.exp(-D_euc / lam)
                rm = np.nanmedian(eval_per_seed_corr(Y_target, P_e, tr_s))
                if rm > best_r_lam:
                    best_r_lam, best_lam = rm, lam
            pred_exp = -sign_d * np.exp(-D_euc / best_lam)
            r_exp = eval_per_seed_corr(Y_target, pred_exp, te_s)

            # 3. Pure Structural Connectome (log(1+SC))
            pred_sc = -sign_d * sc_log
            r_sc = eval_per_seed_corr(Y_target, pred_sc, te_s)

            # Features: [D_euc, exp(-D_euc/best_lam), sc_log] vs [D_euc, exp(-D_euc/best_lam)]
            X_tr_d, X_tr_dsc, y_tr_all = [], [], []
            for s in tr_s:
                m = np.isfinite(Y_target[s]); m[s] = False
                d_v = D_euc[s, m]; e_v = np.exp(-d_v / best_lam); sc_v = sc_log[s, m]
                X_tr_d.append(np.column_stack([d_v, e_v]))
                X_tr_dsc.append(np.column_stack([d_v, e_v, sc_v]))
                y_tr_all.append(Y_target[s, m])
            X_tr_d = np.vstack(X_tr_d); X_tr_dsc = np.vstack(X_tr_dsc); y_tr_all = np.concatenate(y_tr_all)

            pred_rd = np.full((360, 360), np.nan)
            pred_rdsc = np.full((360, 360), np.nan)
            for s in te_s:
                d_v = D_euc[s]; e_v = np.exp(-d_v / best_lam); sc_v = sc_log[s]
                pred_rd[s] = ridge_predict(X_tr_d, y_tr_all, np.column_stack([d_v, e_v]), lam=10.0)
                pred_rdsc[s] = ridge_predict(X_tr_dsc, y_tr_all, np.column_stack([d_v, e_v, sc_v]), lam=10.0)
            r_rd = eval_per_seed_corr(Y_target, pred_rd, te_s)
            r_rdsc = eval_per_seed_corr(Y_target, pred_rdsc, te_s)

            best_sig0, best_r0 = sigmas[0], -9.0
            for sig in sigmas:
                rm = np.nanmedian(eval_per_seed_corr(Y_target, -sign_d * pde_cache[(sig, 0.0)], tr_s))
                if rm > best_r0:
                    best_r0, best_sig0 = rm, sig
            best_sa, best_ra = (best_sig0, 0.0), -9.0
            for sig in sigmas:
                for a in alphas:
                    rm = np.nanmedian(eval_per_seed_corr(Y_target, -sign_d * pde_cache[(sig, a)], tr_s))
                    if rm > best_ra:
                        best_ra, best_sa = rm, (sig, a)
            r_pde0 = eval_per_seed_corr(Y_target, -sign_d * pde_cache[(best_sig0, 0.0)], te_s)
            r_pdec = eval_per_seed_corr(Y_target, -sign_d * pde_cache[best_sa], te_s)

            st_dsc_vs_d = paired_summary(r_rd, r_rdsc)
            st_pde_vs_0 = paired_summary(r_pde0, r_pdec)
            st_dsc_vs_negd = paired_summary(r_d, r_rdsc)
            print(f"  [{target_name} | {sp_name}] NegDist={np.nanmedian(r_d):.3f}, ExpDist(λ={best_lam:.0f})={np.nanmedian(r_exp):.3f}, "
                  f"PureSC={np.nanmedian(r_sc):.3f}, DistRidge={np.nanmedian(r_rd):.3f}, Dist+SC={np.nanmedian(r_rdsc):.3f} "
                  f"(vs DistRidge p={st_dsc_vs_d['p_two_sided']:.2e}, W/T/L={st_dsc_vs_d['win']}/{st_dsc_vs_d['tie']}/{st_dsc_vs_d['loss']}), "
                  f"PDE_Geo(σ={best_sig0:.0f})={np.nanmedian(r_pde0):.3f} -> PDE_Cpl(σ={best_sa[0]:.0f},α={best_sa[1]:.2f})={np.nanmedian(r_pdec):.3f} (p={st_pde_vs_0['p_two_sided']:.2e})", flush=True)
            rows_bench.append({
                "Endpoint": target_name, "Split": sp_name, "N_test": len(te_s),
                "NegDist": np.nanmedian(r_d), "ExpDist": np.nanmedian(r_exp), "PureSC": np.nanmedian(r_sc),
                "DistRidge": np.nanmedian(r_rd), "Dist_plus_SC": np.nanmedian(r_rdsc),
                "p_DistSC_vs_Dist": st_dsc_vs_d["p_two_sided"], "WTL_DistSC": f"{st_dsc_vs_d['win']}/{st_dsc_vs_d['tie']}/{st_dsc_vs_d['loss']}",
                "PDE_Geo_Nested": np.nanmedian(r_pde0), "PDE_Cpl_Nested": np.nanmedian(r_pdec),
                "Selected_PDE_sig_a": f"{best_sa[0]:.0f}/{best_sa[1]:.2f}", "p_PDE_Nested": st_pde_vs_0["p_two_sided"],
            })

        # 10-Fold Site-Grouped Nested CV (pooled across all held-out seeds)
        r_10_d, r_10_rd, r_10_rdsc, r_10_p0, r_10_pc = [], [], [], [], []
        for kf in range(10):
            te_s = folds[kf].tolist()
            tr_s = np.concatenate([folds[j] for j in range(10) if j != kf]).tolist()
            # Tune exp lambda on tr_s
            best_lam = max(lambdas_exp, key=lambda l: np.nanmedian(eval_per_seed_corr(Y_target, -sign_d * np.exp(-D_euc / l), tr_s)))
            X_tr_d, X_tr_dsc, y_tr_all = [], [], []
            for s in tr_s:
                m = np.isfinite(Y_target[s]); m[s] = False
                d_v = D_euc[s, m]; e_v = np.exp(-d_v / best_lam); sc_v = sc_log[s, m]
                X_tr_d.append(np.column_stack([d_v, e_v]))
                X_tr_dsc.append(np.column_stack([d_v, e_v, sc_v]))
                y_tr_all.append(Y_target[s, m])
            X_tr_d = np.vstack(X_tr_d); X_tr_dsc = np.vstack(X_tr_dsc); y_tr_all = np.concatenate(y_tr_all)
            prd, prdsc = np.full((360, 360), np.nan), np.full((360, 360), np.nan)
            for s in te_s:
                d_v = D_euc[s]; e_v = np.exp(-d_v / best_lam); sc_v = sc_log[s]
                prd[s] = ridge_predict(X_tr_d, y_tr_all, np.column_stack([d_v, e_v]), lam=10.0)
                prdsc[s] = ridge_predict(X_tr_dsc, y_tr_all, np.column_stack([d_v, e_v, sc_v]), lam=10.0)
            best_sig0 = max(sigmas, key=lambda sg: np.nanmedian(eval_per_seed_corr(Y_target, -sign_d * pde_cache[(sg, 0.0)], tr_s)))
            best_sa = max([(sg, a) for sg in sigmas for a in alphas],
                          key=lambda sa: np.nanmedian(eval_per_seed_corr(Y_target, -sign_d * pde_cache[sa], tr_s)))
            r_10_d.append(eval_per_seed_corr(Y_target, sign_d * D_euc, te_s))
            r_10_rd.append(eval_per_seed_corr(Y_target, prd, te_s))
            r_10_rdsc.append(eval_per_seed_corr(Y_target, prdsc, te_s))
            r_10_p0.append(eval_per_seed_corr(Y_target, -sign_d * pde_cache[(best_sig0, 0.0)], te_s))
            r_10_pc.append(eval_per_seed_corr(Y_target, -sign_d * pde_cache[best_sa], te_s))
        r_10_d, r_10_rd, r_10_rdsc = np.concatenate(r_10_d), np.concatenate(r_10_rd), np.concatenate(r_10_rdsc)
        r_10_p0, r_10_pc = np.concatenate(r_10_p0), np.concatenate(r_10_pc)
        st_10_dsc = paired_summary(r_10_rd, r_10_rdsc)
        st_10_pde = paired_summary(r_10_p0, r_10_pc)
        print(f"  [{target_name} | 10-Fold Nested CV, N={st_10_dsc['n']}] NegDist={np.nanmedian(r_10_d):.3f}, "
              f"DistRidge={np.nanmedian(r_10_rd):.3f} -> Dist+SC={np.nanmedian(r_10_rdsc):.3f} "
              f"(Δ={st_10_dsc['med_diff']:+.4f}, W/T/L={st_10_dsc['win']}/{st_10_dsc['tie']}/{st_10_dsc['loss']}, p={st_10_dsc['p_two_sided']:.2e}); "
              f"PDE_Geo={np.nanmedian(r_10_p0):.3f} -> PDE_Cpl={np.nanmedian(r_10_pc):.3f} (p={st_10_pde['p_two_sided']:.2e})", flush=True)
        rows_bench.append({
            "Endpoint": target_name, "Split": "10Fold_SiteGrouped_Nested", "N_test": st_10_dsc["n"],
            "NegDist": np.nanmedian(r_10_d), "ExpDist": np.nan, "PureSC": np.nan,
            "DistRidge": np.nanmedian(r_10_rd), "Dist_plus_SC": np.nanmedian(r_10_rdsc),
            "p_DistSC_vs_Dist": st_10_dsc["p_two_sided"], "WTL_DistSC": f"{st_10_dsc['win']}/{st_10_dsc['tie']}/{st_10_dsc['loss']}",
            "PDE_Geo_Nested": np.nanmedian(r_10_p0), "PDE_Cpl_Nested": np.nanmedian(r_10_pc),
            "Selected_PDE_sig_a": "nested", "p_PDE_Nested": st_10_pde["p_two_sided"],
        })
        return rows_bench, (r_10_d, r_10_rd, r_10_rdsc, r_10_p0, r_10_pc)

    b_prob, _ = run_oos_benchmark(prob_ad, "CCEP_Probability", invert_dist=False)
    b_lat, _ = run_oos_benchmark(lat_ad, "CCEP_OnsetLatency", invert_dist=True)
    pd.DataFrame(b_prob + b_lat).to_csv(OUT_V2 / "v2_nested_oos_benchmark.csv", index=False)

    # -----------------------------------------------------------------------
    # [4/5] PRIMARY ENDPOINT: TWO-WAY CLUSTER-ROBUST MILLISECOND ACCELERATION
    # -----------------------------------------------------------------------
    print("\n[4/5] Primary Endpoint: Two-Way Cluster-Robust Latency Acceleration...", flush=True)
    thr_lr = np.percentile(W_lr[np.triu(W_lr > 0, 1)], 60)

    def run_twoway_latency(lat_mat, D_mat, SC_mat, tag_label, d_min=50.0, d_max=110.0, D_surf_mat=None):
        n_reg = lat_mat.shape[0]
        # Coverage covariates: number of valid targets per stimulator and per recorder
        cov_stim = np.sum(np.isfinite(lat_mat), axis=1)
        cov_rec = np.sum(np.isfinite(lat_mat), axis=0)
        m = np.isfinite(lat_mat) & (lat_mat > 5.0) & (lat_mat < 100.0) & (D_mat >= d_min) & (D_mat <= d_max)
        np.fill_diagonal(m, False)
        ii, jj = np.where(m)
        y = lat_mat[ii, jj]
        d = D_mat[ii, jj]
        d_c = (d - 70.0) / 10.0  # per 10 mm
        sc_v = SC_mat[ii, jj]
        sc_bin = (sc_v >= thr_lr).astype(float)
        sc_z = (sc_v - sc_v.mean()) / (sc_v.std() + 1e-12)
        inter_h = ((ii < n_reg // 2) != (jj < n_reg // 2)).astype(float)
        cs = (cov_stim[ii] - cov_stim[ii].mean()) / (cov_stim[ii].std() + 1e-12)
        cr = (cov_rec[jj] - cov_rec[jj].mean()) / (cov_rec[jj].std() + 1e-12)

        # Model A: Binary Shortcut controlling for D_euc, D_euc^2, Inter-hemi, Coverage
        Xa = np.column_stack([np.ones(len(y)), sc_bin, d_c, d_c ** 2, inter_h, cs, cr])
        ba, sea, loa, hia, ta, pa = ols_two_way_cluster(y, Xa, ii, jj)
        # Model B: Continuous log(1+SC) controlling for D_euc, D_euc^2, Inter-hemi, Coverage
        Xb = np.column_stack([np.ones(len(y)), sc_z, d_c, d_c ** 2, inter_h, cs, cr])
        bb, seb, lob, hib, tb, pb = ols_two_way_cluster(y, Xb, ii, jj)

        print(f"  [{tag_label} | {d_min:.0f}-{d_max:.0f}mm, N_pairs={len(y)}, N_sc={int(sc_bin.sum())}] "
              f"Binary SC={ba[1]:+.2f} ms [{loa[1]:+.2f}, {hia[1]:+.2f}] (2-way p={pa[1]:.4f}) | "
              f"Cont logSC={bb[1]:+.2f} ms/SD [{lob[1]:+.2f}, {hib[1]:+.2f}] (2-way p={pb[1]:.4f})", flush=True)

        res = {
            "Cohort_Spec": tag_label, "Dist_Band": f"{d_min:.0f}-{d_max:.0f}mm",
            "N_pairs": len(y), "N_shortcut": int(sc_bin.sum()),
            "Bin_Beta_ms": ba[1], "Bin_CI_lo": loa[1], "Bin_CI_hi": hia[1], "Bin_p_2way": pa[1],
            "Cont_Beta_ms_per_SD": bb[1], "Cont_CI_lo": lob[1], "Cont_CI_hi": hib[1], "Cont_p_2way": pb[1],
        }
        if D_surf_mat is not None:
            intra = (inter_h == 0) & np.isfinite(D_surf_mat[ii, jj])
            if intra.sum() > 80:
                dg = (D_surf_mat[ii[intra], jj[intra]] - 70.0) / 10.0
                Xc = np.column_stack([np.ones(intra.sum()), sc_bin[intra], d_c[intra], dg, cs[intra], cr[intra]])
                bc, _, loc, hic, _, pc = ols_two_way_cluster(y[intra], Xc, ii[intra], jj[intra])
                Xcc = np.column_stack([np.ones(intra.sum()), sc_z[intra], d_c[intra], dg, cs[intra], cr[intra]])
                bcc, _, locc, hicc, _, pcc = ols_two_way_cluster(y[intra], Xcc, ii[intra], jj[intra])
                print(f"    -> Intra-hemi + Surface Geodesic Control (N={intra.sum()}): "
                      f"Bin={bc[1]:+.2f} ms [{loc[1]:+.2f}, {hic[1]:+.2f}] (p={pc[1]:.4f}) | "
                      f"Cont={bcc[1]:+.2f} ms/SD (p={pcc[1]:.4f})", flush=True)
                res["IntraGeo_Bin_ms"] = bc[1]; res["IntraGeo_Bin_p"] = pc[1]
                res["IntraGeo_Cont_ms"] = bcc[1]; res["IntraGeo_Cont_p"] = pcc[1]
        return res

    lat_rows = []
    lat_rows.append(run_twoway_latency(lat_ad, D_euc, sc_log, "Adult_Glasser360_Primary", 50, 110, D_surf))
    lat_rows.append(run_twoway_latency(lat_ad, D_euc, sc_log, "Adult_Glasser360_Broad", 30, 130, D_surf))
    lat_rows.append(run_twoway_latency(lat_ped, D_euc, sc_log, "Pediatric_Glasser360", 50, 110, D_surf))
    for d1, d2 in [(35, 50), (50, 65), (65, 80), (80, 110)]:
        lat_rows.append(run_twoway_latency(lat_ad, D_euc, sc_log, f"Adult_Band_{d1}_{d2}", d1, d2, D_surf))
    pd.DataFrame(lat_rows).to_csv(OUT_V2 / "twoway_cluster_latency.csv", index=False)
    print("\nPrimary pipeline complete.", flush=True)

if __name__ == "__main__":
    main()
