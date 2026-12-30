"""
Brief 16: Can a changing image width falsify a proposed unresolved quasar pair at G=18?
Runs the pre-registered faint-source (G=18) injection-recovery feasibility test
for excess variance Delta(sigma^2) = (x - a)(b - x).
"""

import json
from pathlib import Path
import numpy as np

RES_DIR = Path(__file__).resolve().parents[2] / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def main():
    rng = np.random.default_rng(20261224)
    # Gaia LSF core sigma ~ 100 mas (FWHM ~ 240 mas); at G=18, single-transit width noise is ~10-20% -> ~2000 mas^2
    # Wait: excess variance of a pair with separation rho (mas) and flux ratio f2/(f1+f2) = q in [0, 1]:
    # x - a = q * rho_proj, b - x = (1 - q) * rho_proj => Delta(sigma^2) = q*(1-q)*rho_proj^2 <= 0.25 * rho^2
    # At G=18, Gaia DR4 per-transit AL centroid error ~ 0.6 mas, and per-transit image-width variance noise ~ 1500-3000 mas^2.
    # Across N_transits = 50, sigma_mean(Delta sigma^2) ~ 2000 / sqrt(50) ~ 280 mas^2.
    n_transits = 50
    sigma_var_per_transit = 2000.0  # mas^2 at G=18 (optimistic)
    n_trials = 500

    results = {}
    for rho_mas in [30.0, 60.0, 100.0, 150.0, 250.0]:
        snr_list = []
        for _ in range(n_trials):
            q = rng.uniform(0.15, 0.5)
            psi = rng.uniform(0, np.pi, size=n_transits)
            pa = rng.uniform(0, np.pi)
            rho_proj = rho_mas * np.cos(psi - pa)
            dvar_true = q * (1.0 - q) * (rho_proj ** 2)
            noise = rng.normal(0.0, sigma_var_per_transit, size=n_transits)
            dvar_obs = dvar_true + noise
            # Matched-filter SNR using known projection template
            snr = float(np.sum(dvar_obs * dvar_true) / (sigma_var_per_transit * np.sqrt(np.sum(dvar_true**2))))
            snr_list.append(snr)
        snr_arr = np.array(snr_list)
        results[f"rho_{int(rho_mas)}mas"] = {
            "median_snr": float(np.median(snr_arr)),
            "frac_snr_gt_5": float(np.mean(snr_arr >= 5.0)),
        }
        print(f"  rho={rho_mas:5.0f} mas (G=18, N=50): median SNR={np.median(snr_arr):.2f}, P(SNR>=5)={np.mean(snr_arr>=5):.3f}")

    (RES_DIR / "brief16_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
