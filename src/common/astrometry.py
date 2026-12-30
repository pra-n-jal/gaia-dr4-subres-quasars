"""
Astrometric 5-parameter along-scan (AL) residual extraction for Gaia DR4 EPOCH_ASTROMETRY.
"""

import numpy as np
import pandas as pd


def _parse_tuple_cell(val, as_bool: bool = False) -> np.ndarray:
    """Parse Gaia DR4 DATAMODEL_STANDARD tuple string '(a, b, c)' into a 1D numpy array."""
    if isinstance(val, (list, tuple, np.ndarray)):
        arr = list(val)
    else:
        s = str(val).strip()
        if s.startswith("(") and s.endswith(")"):
            s = s[1:-1]
        if not s:
            return np.array([], dtype=bool if as_bool else float)
        arr = [x.strip() for x in s.split(",")]
    if as_bool:
        return np.array([str(x).lower() in ("true", "1", "t") for x in arr], dtype=bool)
    out = []
    for x in arr:
        try:
            out.append(float(x))
        except ValueError:
            out.append(np.nan)
    return np.array(out, dtype=float)


def fit_5param_al_residuals(ea_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Given a Gaia DR4 EPOCH_ASTROMETRY DataFrame (DATAMODEL_STANDARD per-transit CCD arrays),
    extract per-transit median (t_days_tcb, scan_pos_angle_rad, al_residual_mas, sigma_al_mas).
    """
    rows = []
    has_used = "used_by_agis_al" in ea_df.columns
    for _, r in ea_df.iterrows():
        t_arr = _parse_tuple_cell(r.get("obs_time_tcb", "")) / 86400e9  # ns -> days
        al_arr = _parse_tuple_cell(r.get("centroid_pos_al", ""))
        err_arr = _parse_tuple_cell(r.get("centroid_pos_error_al", ""))
        psi_arr = _parse_tuple_cell(r.get("scan_pos_angle", ""))
        try:
            pf = float(r.get("parallax_factor_al", np.nan))
        except (TypeError, ValueError):
            continue

        n_ccd = min(len(t_arr), len(al_arr), len(err_arr), len(psi_arr))
        if n_ccd == 0 or not np.isfinite(pf):
            continue
        t_arr, al_arr, err_arr, psi_arr = t_arr[:n_ccd], al_arr[:n_ccd], err_arr[:n_ccd], psi_arr[:n_ccd]
        mask = np.isfinite(t_arr) & np.isfinite(al_arr) & np.isfinite(err_arr) & np.isfinite(psi_arr) & (err_arr > 0)
        if has_used:
            u_arr = _parse_tuple_cell(r["used_by_agis_al"], as_bool=True)[:n_ccd]
            if len(u_arr) == n_ccd and np.sum(mask & u_arr) >= 3:
                mask = mask & u_arr
        if np.sum(mask) < 2:
            continue

        w = 1.0 / (err_arr[mask] ** 2)
        al_t = float(np.sum(w * al_arr[mask]) / np.sum(w))
        err_t = float(1.0 / np.sqrt(np.sum(w)))
        t_t = float(np.median(t_arr[mask]))
        psi_t = float(np.median(psi_arr[mask]))
        rows.append((t_t, al_t, max(err_t, 0.03), pf, psi_t))

    if len(rows) < 12:
        return np.array([]), np.array([]), np.array([]), np.array([])

    grp = pd.DataFrame(rows, columns=["t", "al", "err", "pf", "psi"]).sort_values("t").reset_index(drop=True)
    t = grp["t"].to_numpy(dtype=float)
    al = grp["al"].to_numpy(dtype=float)
    err = grp["err"].to_numpy(dtype=float)
    pf = grp["pf"].to_numpy(dtype=float)
    psi = np.deg2rad(grp["psi"].to_numpy(dtype=float))

    t_yr = (t - np.median(t)) / 365.25
    X = np.column_stack([
        np.sin(psi),
        np.cos(psi),
        t_yr * np.sin(psi),
        t_yr * np.cos(psi),
        pf,
    ])
    w = 1.0 / (err**2)
    XtW = X.T * w
    try:
        beta = np.linalg.solve(XtW @ X + 1e-6 * np.eye(5), XtW @ al)
        res = al - X @ beta
    except np.linalg.LinAlgError:
        res = al - np.median(al)

    return t, psi, res, err
