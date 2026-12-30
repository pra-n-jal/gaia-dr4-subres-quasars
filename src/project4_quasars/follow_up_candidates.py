"""
Track 4 Follow-Up:
1. Lagged VIM cross-correlation (distinguishing gravitationally lensed quasars with
   time delay Delta_t from zero-lag dual AGN).
2. Gaia DR4 5-arcsecond neighbor cone search around the 5 VIM candidates.
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from common.gaia_client import query_gaia_adql, fetch_datalink_epoch
from project1_microlensing.run_project1 import fit_5param_al_residuals

RES_DIR = ROOT / "results"


def lagged_vim_scan(t_astro: np.ndarray, al_res: np.ndarray, ep_df: pd.DataFrame) -> dict[str, float]:
    """
    Scan time lags tau in [-120, +120] days between G-band flux and AL astrometric residual.
    A gravitationally lensed QSO with time delay Delta_t shows stronger correlation at non-zero lag.
    """
    df_p = ep_df.copy()
    for col in ["g_obs_time", "g_mag"]:
        df_p[col] = pd.to_numeric(df_p[col], errors="coerce")
    df_p = df_p.dropna(subset=["g_obs_time", "g_mag"]).sort_values("g_obs_time")
    t_p = df_p["g_obs_time"].to_numpy(dtype=float)
    dg_p = df_p["g_mag"].to_numpy(dtype=float) - np.median(df_p["g_mag"].to_numpy(dtype=float))

    lags = np.linspace(-120.0, 120.0, 49)
    best_abs_r = 0.0
    best_lag = 0.0
    r_zero = 0.0
    for lag in lags:
        dg_interp = np.interp(t_astro - lag, t_p, dg_p)
        if np.std(dg_interp) > 1e-4 and np.std(al_res) > 1e-4:
            r = float(np.corrcoef(dg_interp, al_res)[0, 1])
            if abs(lag) < 1e-6:
                r_zero = r
            if abs(r) > best_abs_r:
                best_abs_r = abs(r)
                best_lag = float(lag)

    return {
        "r_zero_lag": r_zero,
        "best_lag_days": best_lag,
        "best_abs_r_lag": best_abs_r,
        "lag_gain": float(best_abs_r - abs(r_zero)),
    }


def main():
    ranked = pd.read_csv(RES_DIR / "project4_qso_vim_ranked.csv")
    cands = ranked[(ranked["group"] == "candidate") & (ranked["classification"] != "Single Variable QSO")].copy()
    print(f"Following up {len(cands)} VIM QSO candidates...")

    follow_rows = []
    for _, row in cands.iterrows():
        sid = int(row["source_id"])
        ra, dec = float(row["ra"]), float(row["dec"])

        # 1. Lagged VIM scan using cached DataLink
        ea = fetch_datalink_epoch(sid, "EPOCH_ASTROMETRY")
        ep = fetch_datalink_epoch(sid, "EPOCH_PHOTOMETRY")
        lag_info = {"r_zero_lag": 0.0, "best_lag_days": 0.0, "best_abs_r_lag": 0.0, "lag_gain": 0.0}
        if ea is not None and ep is not None:
            t, _, al_res, _ = fit_5param_al_residuals(ea)
            if len(t) >= 12:
                lag_info = lagged_vim_scan(t, al_res, ep)

        # 2. Gaia DR4 5-arcsecond neighbor cone search
        q_nbr = f"""
        SELECT source_id, ra, dec, phot_g_mean_mag, parallax, ruwe
        FROM gaiadr4.gaia_source
        WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, 0.00139)) = 1
        """
        nbr_df = query_gaia_adql(q_nbr, cache_name=f"p4_nbr_{sid}")
        n_neighbors = int((nbr_df["source_id"].astype(int) != sid).sum())

        follow_rows.append({
            "source_id": sid,
            "ra": ra,
            "dec": dec,
            "g_mag": float(row["g_mag"]),
            "ruwe": float(row["ruwe"]),
            "classification": row["classification"],
            "vim_delta_chi2": float(row["vim_delta_chi2"]),
            "vim_slope_mas_per_mag": float(row["vim_slope_mas_per_mag"]),
            "n_gaia_neighbors_5arcsec": n_neighbors,
            **lag_info,
        })

    out_df = pd.DataFrame(follow_rows)
    out_df.to_csv(RES_DIR / "project4_followup.csv", index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
