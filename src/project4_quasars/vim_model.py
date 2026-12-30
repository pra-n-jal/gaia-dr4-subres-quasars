"""
Track 4: Variability-Induced Mover (VIM) Joint Astrometric-Photometric Model
for Sub-Resolution Dual and Lensed Quasars in Gaia DR4.
"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


def fit_vim_observables(
    t_astro: np.ndarray,
    al_res_mas: np.ndarray,
    al_err_mas: np.ndarray,
    scan_angle_rad: np.ndarray,
    ep_df: pd.DataFrame,
) -> dict[str, float]:
    """
    Compute joint astrometric-photometric VIM observables:
      - dx/dG slope (mas/mag): linear coupling between photocentre shift and G flux change
      - Lagged vs zero-lag correlation (lensed QSO time delay vs simultaneous dual AGN)
      - Chromaticity d(BP-RP)/dG (star-QSO blend vs single AGN bluer-when-brighter)
      - 2D photocentre projection consistency
    """
    df_p = ep_df.copy()
    for col in ["g_obs_time", "g_mag", "g_flux"]:
        df_p[col] = pd.to_numeric(df_p[col], errors="coerce")
    df_p = df_p.dropna(subset=["g_obs_time", "g_mag", "g_flux"])
    t_p = df_p["g_obs_time"].to_numpy(dtype=float)
    g_mag = df_p["g_mag"].to_numpy(dtype=float)
    g_med = np.median(g_mag)
    dg_p = g_mag - g_med

    # Match G and BP-RP to astrometric epochs
    dg_matched = np.zeros(len(t_astro))
    valid_mask = np.zeros(len(t_astro), dtype=bool)
    for i, ta in enumerate(t_astro):
        idx = np.argmin(np.abs(t_p - ta))
        if abs(t_p[idx] - ta) < 1.0:
            dg_matched[i] = dg_p[idx]
            valid_mask[i] = True

    if np.sum(valid_mask) < 10:
        return {
            "n_matched": int(np.sum(valid_mask)),
            "al_rms_mas": float(np.sqrt(np.mean(al_res_mas**2))),
            "g_std_mag": float(np.std(g_mag)),
            "vim_slope_mas_per_mag": 0.0,
            "vim_r_zero": 0.0,
            "vim_r_lag_max": 0.0,
            "vim_p_value": 1.0,
            "color_slope": 0.0,
            "vim_chi2_red": 1.0,
        }

    dg_v = dg_matched[valid_mask]
    al_v = al_res_mas[valid_mask]
    err_v = al_err_mas[valid_mask]
    psi_v = scan_angle_rad[valid_mask]

    # Fit 2D VIM vector (vx, vy) in mas/mag: al_v ~ (vx*sin(psi) + vy*cos(psi)) * dg_v
    X_vim = np.column_stack([dg_v * np.sin(psi_v), dg_v * np.cos(psi_v)])
    w = 1.0 / np.maximum(err_v, 0.05) ** 2
    XtW = X_vim.T * w
    try:
        v_vec = np.linalg.solve(XtW @ X_vim + 1e-6 * np.eye(2), XtW @ al_v)
        pred = X_vim @ v_vec
        vim_amp = float(np.hypot(v_vec[0], v_vec[1]))
        chi2_null = float(np.sum(w * (al_v**2)))
        chi2_vim = float(np.sum(w * ((al_v - pred) ** 2)))
        delta_chi2 = max(0.0, chi2_null - chi2_vim)
        chi2_red = float(chi2_vim / max(len(al_v) - 2, 1))
    except np.linalg.LinAlgError:
        vim_amp = 0.0
        delta_chi2 = 0.0
        chi2_red = 1.0

    # Zero-lag correlation between |al_v| or projected al_v and dg_v
    if np.std(dg_v) > 1e-4 and np.std(al_v) > 1e-4:
        r_zero, p_val = pearsonr(dg_v, al_v)
    else:
        r_zero, p_val = 0.0, 1.0

    # Chromaticity: d(BP-RP) vs dG
    color_slope = 0.0
    if "bp_mag" in df_p.columns and "rp_mag" in df_p.columns:
        c_df = df_p.dropna(subset=["g_mag", "bp_mag", "rp_mag"])
        if len(c_df) >= 8:
            bprp = (c_df["bp_mag"] - c_df["rp_mag"]).to_numpy(dtype=float)
            gm = c_df["g_mag"].to_numpy(dtype=float)
            if np.std(gm) > 1e-3:
                color_slope = float(np.polyfit(gm - np.median(gm), bprp - np.median(bprp), 1)[0])

    return {
        "n_matched": int(np.sum(valid_mask)),
        "al_rms_mas": float(np.sqrt(np.mean(al_v**2))),
        "g_std_mag": float(np.std(dg_v)),
        "vim_slope_mas_per_mag": vim_amp,
        "vim_delta_chi2": float(delta_chi2),
        "vim_r_zero": float(r_zero),
        "vim_p_value": float(p_val),
        "color_slope": color_slope,
        "vim_chi2_red": chi2_red,
    }


def classify_qso_candidate(obs: dict[str, float], ruwe: float) -> tuple[str, float]:
    """
    Physics-based 4-class disambiguation score:
      - Dual AGN / Lensed QSO: strong VIM coupling (delta_chi2 > 12, vim_slope > 0.5 mas/mag) + bluer-when-brighter or neutral chromaticity
      - Star-QSO Blend: strong VIM coupling + redder-when-brighter or extreme color shift
      - Single Variable QSO: low VIM coupling (delta_chi2 < 6)
    """
    dchi2 = obs.get("vim_delta_chi2", 0.0)
    slope = obs.get("vim_slope_mas_per_mag", 0.0)
    c_slope = obs.get("color_slope", 0.0)

    if dchi2 >= 12.0 and slope >= 0.4:
        if abs(c_slope) > 0.8:
            return "Star-QSO Blend / Chromatic", float(dchi2)
        return "Dual / Lensed QSO Candidate", float(dchi2 * (1.0 + 0.1 * ruwe))
    elif dchi2 >= 6.0 and slope >= 0.25:
        return "Marginal VIM QSO", float(dchi2)
    else:
        return "Single Variable QSO", float(dchi2)
