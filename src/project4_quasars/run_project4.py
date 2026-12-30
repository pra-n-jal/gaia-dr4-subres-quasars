"""
Track 4 End-to-End Pipeline:
Sub-Resolution Inference of Dual and Lensed Quasars from Time-Resolved
Astrometric and Photometric Measurements in Gaia DR4.
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from common.gaia_client import query_gaia_adql, fetch_datalink_batch
from common.astrometry import fit_5param_al_residuals
from project4_quasars.vim_model import fit_vim_observables, classify_qso_candidate

FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=== TRACK 4: SUB-RESOLUTION DUAL & LENSED QUASARS (GAIA DR4 VIM) ===")

    # 1. Query Gaia DR4 high-RUWE QSO candidates (potential unresolved dual/lensed QSOs)
    q_qso = """
    SELECT TOP 30
        gs.source_id, gs.ra, gs.dec, gs.phot_g_mean_mag, gs.bp_rp,
        gs.parallax, gs.ruwe, gs.astrometric_excess_noise,
        gs.astrometric_matched_transits
    FROM gaiadr4.qso_candidates AS q
    JOIN gaiadr4.gaia_source AS gs ON q.source_id = gs.source_id
    WHERE gs.phot_g_mean_mag BETWEEN 15.5 AND 19.2
      AND gs.ruwe BETWEEN 1.25 AND 5.0
      AND gs.astrometric_excess_noise > 0.3
      AND gs.astrometric_matched_transits >= 20
      AND ABS(gs.parallax) < 0.8
    """
    qso_df = query_gaia_adql(q_qso, cache_name="p4_high_ruwe_qsos").sort_values("astrometric_excess_noise", ascending=False).reset_index(drop=True)
    print(f"Retrieved {len(qso_df)} high-RUWE Gaia DR4 QSO candidates.")

    # 2. Query Gaia CRF4 control quasars (low RUWE, astrometrically well-behaved)
    q_crf = """
    SELECT TOP 15
        gs.source_id, gs.ra, gs.dec, gs.phot_g_mean_mag, gs.bp_rp,
        gs.parallax, gs.ruwe, gs.astrometric_excess_noise,
        gs.astrometric_matched_transits
    FROM gaiadr4.gaia_crf4 AS c
    JOIN gaiadr4.gaia_source AS gs ON c.source_id = gs.source_id
    WHERE gs.phot_g_mean_mag BETWEEN 16.0 AND 18.5
      AND gs.ruwe < 1.1
      AND gs.astrometric_matched_transits >= 20
    """
    crf_df = query_gaia_adql(q_crf, cache_name="p4_crf4_controls").sort_values("phot_g_mean_mag").reset_index(drop=True)
    print(f"Retrieved {len(crf_df)} Gaia-CRF4 control quasars.")

    # 3. Fetch DataLink EPOCH_ASTROMETRY & EPOCH_PHOTOMETRY concurrently
    qso_ids = [int(x) for x in qso_df["source_id"].head(12).tolist()]
    crf_ids = [int(x) for x in crf_df["source_id"].head(6).tolist()]
    all_ids = qso_ids + crf_ids
    print(f"Fetching DataLink epoch data for {len(all_ids)} quasars...")
    ea_map = fetch_datalink_batch(all_ids, "EPOCH_ASTROMETRY", max_workers=4)
    ep_map = fetch_datalink_batch(all_ids, "EPOCH_PHOTOMETRY", max_workers=4)

    records = []
    best_cand_series = None

    def process_group(df_in: pd.DataFrame, group_name: str, limit: int):
        nonlocal best_cand_series
        for _, row in df_in.head(limit).iterrows():
            sid = int(row["source_id"])
            ea, ep = ea_map.get(sid), ep_map.get(sid)
            if ea is None or ep is None or len(ea) < 15 or len(ep) < 15:
                continue
            t, psi, al_res, al_err = fit_5param_al_residuals(ea)
            if len(t) < 12:
                continue
            obs = fit_vim_observables(t, al_res, al_err, psi, ep)
            cls_label, score = classify_qso_candidate(obs, float(row["ruwe"]))
            rec = {
                "source_id": sid,
                "group": group_name,
                "ra": float(row["ra"]),
                "dec": float(row["dec"]),
                "g_mag": float(row["phot_g_mean_mag"]),
                "ruwe": float(row["ruwe"]),
                "excess_noise_mas": float(row["astrometric_excess_noise"]),
                "classification": cls_label,
                "vim_score": score,
                **obs,
            }
            records.append(rec)
            if group_name == "candidate" and (best_cand_series is None or score > best_cand_series[0]["vim_score"]):
                best_cand_series = (rec, t, psi, al_res, al_err, ep)

    process_group(qso_df, "candidate", 12)
    process_group(crf_df, "crf4_control", 6)

    res_df = pd.DataFrame(records).sort_values("vim_score", ascending=False).reset_index(drop=True)
    res_df.to_csv(RES_DIR / "project4_qso_vim_ranked.csv", index=False)

    cand_sub = res_df[res_df["group"] == "candidate"]
    ctrl_sub = res_df[res_df["group"] == "crf4_control"]
    print(f"Processed {len(cand_sub)} QSO candidates and {len(ctrl_sub)} CRF4 controls.")

    # 4. Plot Diagnostic Figures
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=160)
    if len(ctrl_sub) > 0:
        axes[0].scatter(ctrl_sub["vim_slope_mas_per_mag"], ctrl_sub["vim_delta_chi2"],
                        c="#1f77b4", s=60, alpha=0.8, label="Gaia-CRF4 Controls (RUWE < 1.1)")
    if len(cand_sub) > 0:
        axes[0].scatter(cand_sub["vim_slope_mas_per_mag"], cand_sub["vim_delta_chi2"],
                        c="#d62728", s=75, marker="^", alpha=0.85, label="High-RUWE QSO Candidates")
    axes[0].axhline(12.0, color="gray", ls="--", lw=1, label="VIM Detection Threshold ($\\Delta\\chi^2 = 12$)")
    axes[0].axvline(0.4, color="gray", ls=":", lw=1)
    axes[0].set_xlabel("2D VIM Coupling Slope $|dx/dG|$ (mas / mag)")
    axes[0].set_ylabel("VIM Improvement $\\Delta\\chi^2$")
    axes[0].set_title("Sub-Resolution Dual/Lensed QSO VIM Screening")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    if best_cand_series is not None:
        rec, t, psi, al_res, al_err, ep = best_cand_series
        df_p = ep.dropna(subset=["g_obs_time", "g_mag"]).copy()
        t_p = df_p["g_obs_time"].to_numpy(dtype=float)
        dg_p = df_p["g_mag"].to_numpy(dtype=float) - np.median(df_p["g_mag"].to_numpy(dtype=float))
        dg_m, al_m, err_m = [], [], []
        for i, ta in enumerate(t):
            idx = np.argmin(np.abs(t_p - ta))
            if abs(t_p[idx] - ta) < 1.0:
                dg_m.append(dg_p[idx])
                al_m.append(al_res[i])
                err_m.append(al_err[i])
        axes[1].errorbar(dg_m, al_m, yerr=err_m, fmt="o", ms=5, color="#6b3fa0", alpha=0.85)
        axes[1].axhline(0, color="gray", ls="--", lw=0.9)
        axes[1].axvline(0, color="gray", ls="--", lw=0.9)
        axes[1].set_xlabel("Photometric Excursion $\\Delta G$ (mag)")
        axes[1].set_ylabel("AL Astrometric Residual (mas)")
        axes[1].set_title(f"Top VIM QSO {rec['source_id']} ($\\Delta\\chi^2={rec['vim_delta_chi2']:.1f}$, slope={rec['vim_slope_mas_per_mag']:.2f})")
        axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_qso_vim_results.png", dpi=160)
    plt.close(fig)

    n_dual = int((cand_sub["classification"] == "Dual / Lensed QSO Candidate").sum()) if len(cand_sub) > 0 else 0
    summary = {
        "qso_candidates_analyzed": int(len(cand_sub)),
        "crf4_controls_analyzed": int(len(ctrl_sub)),
        "n_dual_lensed_candidates": n_dual,
        "ctrl_median_delta_chi2": float(ctrl_sub["vim_delta_chi2"].median()) if len(ctrl_sub) > 0 else 0.0,
        "cand_median_delta_chi2": float(cand_sub["vim_delta_chi2"].median()) if len(cand_sub) > 0 else 0.0,
        "top_candidates": cand_sub.head(5).to_dict(orient="records") if len(cand_sub) > 0 else [],
    }
    with open(RES_DIR / "project4_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Track 4 complete. Dual/Lensed candidates:", n_dual)


if __name__ == "__main__":
    main()
