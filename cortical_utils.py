"""Shared cortical surface-mesh, Laplace-Beltrami eigenmode, and graph-Laplacian utilities."""
import base64
import xml.etree.ElementTree as ET
import zlib
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh


def load_gii_surface(gii_path):
    """Load vertex coordinates and triangle faces from a Gifti (.surf.gii) file."""
    xml = ET.parse(gii_path)
    coords, faces = None, None
    for arr in xml.findall(".//DataArray"):
        intent = arr.attrib.get("Intent", "")
        raw = zlib.decompress(base64.b64decode(arr.find("Data").text), 47)
        if "POINTSET" in intent or (coords is None and arr.attrib.get("DataType") == "NIFTI_TYPE_FLOAT32"):
            coords = np.frombuffer(raw, dtype="<f4").reshape(-1, 3).astype(np.float64)
        else:
            faces = np.frombuffer(raw, dtype="<i4").reshape(-1, 3).astype(np.int64)
    return coords, faces


def compute_hemi_lbo(coords, faces, n_modes=25):
    """Compute cotangent-weight Laplace-Beltrami eigenmodes on a triangulated cortical mesh."""
    n = len(coords)
    v0, v1, v2 = coords[faces[:, 0]], coords[faces[:, 1]], coords[faces[:, 2]]
    e0, e1, e2 = v2 - v1, v0 - v2, v1 - v0
    dbl_area = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    area = 0.5 * dbl_area
    eps = 1e-12
    cot0 = np.sum(-e2 * e1, axis=1) / np.maximum(dbl_area, eps)
    cot1 = np.sum(-e0 * e2, axis=1) / np.maximum(dbl_area, eps)
    cot2 = np.sum(-e1 * e0, axis=1) / np.maximum(dbl_area, eps)
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    rows = np.concatenate([i1, i2, i2, i0, i0, i1])
    cols = np.concatenate([i2, i1, i0, i2, i1, i0])
    vals = 0.5 * np.concatenate([cot0, cot0, cot1, cot1, cot2, cot2])
    W = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    D = sparse.diags(np.asarray(W.sum(axis=1)).ravel())
    L = D - W + 1e-8 * sparse.eye(n, format="csr")
    m_diag = np.bincount(
        np.concatenate([i0, i1, i2]),
        weights=np.concatenate([area / 3.0, area / 3.0, area / 3.0]),
        minlength=n,
    ) + 1e-12
    M = sparse.diags(m_diag)
    evals, evecs = eigsh(L, k=n_modes, M=M, sigma=1e-6, which="LM")
    idx = np.argsort(evals)
    return evecs[:, idx], evals[idx]


def norm_laplacian(W):
    """Symmetric normalized graph Laplacian for an undirected non-negative weight matrix."""
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    deg = W.sum(axis=1)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    return np.eye(len(W)) - (inv_sqrt[:, None] * W * inv_sqrt[None, :])


def r2_subspace(X, y):
    """Ordinary least-squares R^2 and fitted values for a linear subspace X with intercept."""
    Xd = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    yhat = Xd @ beta
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2) + 1e-12
    return max(0.0, 1.0 - ss_res / ss_tot), yhat
