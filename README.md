# Gaia DR4 Sub-Resolution Inference of Dual & Lensed Quasars

Sub-resolution astrometric and photometric inference pipeline for detecting and disambiguating unresolved dual AGN, gravitationally lensed quasars, star–QSO blends, and extended host-galaxy systematics in **Gaia DR4** epoch data.

![Project 4 Pipeline DAG](figures/dag_project4.png)

---

## 1. Scientific Motivation

Two unresolved point sources at sky positions $x_1, x_2$ with time-varying fluxes $F_1(t), F_2(t)$ produce a combined photocentre — a **Variability-Induced Mover (VIM)**:

$$x(t) = \frac{F_1(t)\,x_1 + F_2(t)\,x_2}{F_1(t) + F_2(t)}$$

Even when the angular separation $|x_1 - x_2| \sim 10\text{–}300\text{ mas}$ lies below Gaia's diffraction/LSF resolution limit, independent or time-delayed flux variations drive a measurable along-scan (AL) astrometric shift $\Delta x(t)$ correlated with the $G$-band magnitude variation $\Delta G(t)$ and color variation $\Delta(BP - RP)(t)$.

This repository contains:
1. **Track 4 v1 (`run_project4.py`, `vim_model.py`):** Gaia DR4 ADQL sample selection (`gaiadr4.qso_candidates` with elevated `ruwe` vs. `gaiadr4.gaia_crf4` controls), DataLink `EPOCH_ASTROMETRY` + `EPOCH_PHOTOMETRY` extraction, 5-parameter AL residual fitting, and zero-lag / lagged VIM scoring.
2. **Track 4 v2 (`track4_v2_bayesian.py`):** Rigorous 5-hypothesis BIC model comparison (`M0_Systematics` with scan-angle harmonics $\cos\psi, \sin\psi, \cos 2\psi, \sin 2\psi$, `M1_HostGalaxy`, `M2_StarBlend`, `M3_DualAGN`, `M4_LensedQSO`), 500-trial Damped Random Walk (DRW) red-noise lag look-elsewhere calibration, and `gaiadr4.spurious_signal` / SIMBAD cross-matching.
3. **Follow-Up & Feasibility (`follow_up_candidates.py`, `check_spurious_simbad.py`, `brief16_qso_width.py`):** Neighbor-density checks, lag-gain diagnostics, and a companion injection-recovery feasibility test for excess image-width variance $\Delta(\sigma^2) = q(1-q)\rho_{\rm proj}^2$ at $G = 18$.

---

## 2. Repository Structure

```text
gaia-dr4-subres-quasars/
├── README.md
├── requirements.txt
├── docs/
│   ├── 04_dual_lensed_quasars.md                  # Track 4 scientific specification
│   └── 16_unresolved_quasar_pairs_feasibility.md  # Faint-source image-width feasibility spec
├── src/
│   ├── common/
│   │   ├── gaia_client.py                         # Gaia DR4 TAP/ADQL & DataLink client
│   │   └── astrometry.py                          # 5-parameter AL residual extraction
│   └── project4_quasars/
│       ├── vim_model.py                           # VIM observables & 4-class heuristic classifier
│       ├── run_project4.py                        # End-to-end Track 4 v1 pipeline
│       ├── track4_v2_bayesian.py                  # v2 5-model BIC + DRW lag calibration
│       ├── follow_up_candidates.py                # 5" neighbor & lag-gain follow-up
│       ├── check_spurious_simbad.py               # gaiadr4.spurious_signal & SIMBAD cross-match
│       └── brief16_qso_width.py                   # G=18 image-width Delta(sigma^2) feasibility
├── results/
│   ├── project4_summary.json
│   ├── project4_v2_summary.json
│   ├── project4_qso_vim_ranked.csv
│   ├── project4_v2_bayesian_ranked.csv
│   ├── project4_followup.csv
│   └── brief16_results.json
├── figures/
│   ├── dag_project4.png
│   ├── fig1_qso_vim_results.png
│   └── fig2_v2_bayesian_models.png
└── data/
    └── cache/
        └── p4_*.parquet                           # Cached Gaia DR4 ADQL & neighbor tables
```

---

## 3. Key Results & Honest Caveats

### Track 4 v1 (`results/project4_summary.json`)
- **Sample:** `12` high-RUWE `gaiadr4.qso_candidates` vs. `6` `gaiadr4.gaia_crf4` control quasars with DataLink `EPOCH_ASTROMETRY` + `EPOCH_PHOTOMETRY`.
- **VIM Signal:** High-RUWE candidates show median $\Delta\chi^2_{\rm VIM} = 41.79$ vs. `2.41` for CRF4 controls, with `5` flagged as `Dual / Lensed QSO Candidate` (`423598094538500224`, `34041330968214528`, `360927546655412480`, `371795149649488000`, `107604083410606464`).

![Track 4 v1 VIM Results](figures/fig1_qso_vim_results.png)

### Track 4 v2 Bayesian Disambiguation (`results/project4_v2_summary.json`)
- **Scan-Angle Detrending & BIC Model Selection:** After subtracting Gaia scan-angle harmonics ($\cos\psi, \sin\psi, \cos 2\psi, \sin 2\psi$) in `M0_Systematics` and calibrating time-lagged cross-correlations against 500 DRW red-noise realizations:
  - `379344228982123264` ($G=18.11, \text{RUWE}=2.26$): $\Delta\chi^2_{\rm VIM} = 175.84$, `best_lag = -5.0 d`, `drw_calibrated_p_val = 0.0`, `P(M4_LensedQSO) = 1.0`.
  - `107604083410606464` ($G=19.12, \text{RUWE}=1.55$): $\Delta\chi^2_{\rm VIM} = 68.43$, `best_lag = -45.0 d`, `drw_calibrated_p_val = 0.0`, `P(M4_LensedQSO) = 1.0` (note: `6` Gaia neighbors within $5''$ in `project4_followup.csv`).
  - `371795149649488000` ($G=18.83, \text{RUWE}=1.63$): $\Delta\chi^2_{\rm VIM} = 79.23$, `best_lag = -20.0 d`, `drw_calibrated_p_val = 0.036`, `P(M4_LensedQSO) = 0.9998`.
  - `360927546655412480` ($G=18.11, \text{RUWE}=2.56$): reclassified to **`M1_HostGalaxy`** (`P = 0.9689`) after scan-angle detrending.
- **Important Caveats:**
  - All 7 top v2 candidates carry `in_spurious_signal: true` in `project4_v2_summary.json`, and the automated SIMBAD query hit a service error (`ERR:Unable to access the capabilit`), so external host-galaxy/artifact vetting via high-resolution imaging (HST/JWST/Euclid/Pan-STARRS) is required before claiming confirmed lenses or dual AGN.

![Track 4 v2 Bayesian Model Comparison](figures/fig2_v2_bayesian_models.png)

### Companion Image-Width Feasibility (`results/brief16_results.json`)
- Injection-recovery simulation of excess image-width variance $\Delta(\sigma^2) = q(1-q)\rho_{\rm proj}^2$ at $G = 18$, $N = 50$ transits ($\sigma_{\Delta\sigma^2} = 2000\text{ mas}^2$/transit):
  - $\rho = 30\text{ mas}$: median SNR $= 0.43$, $P(\text{SNR}\ge 5) = 0.000$
  - $\rho = 60\text{ mas}$: median SNR $= 1.60$, $P(\text{SNR}\ge 5) = 0.000$
  - $\rho = 100\text{ mas}$: median SNR $= 4.49$, $P(\text{SNR}\ge 5) = 0.346$
  - $\rho = 150\text{ mas}$: median SNR $= 10.63$, $P(\text{SNR}\ge 5) = 0.996$
  - $\rho = 250\text{ mas}$: median SNR $= 29.30$, $P(\text{SNR}\ge 5) = 1.000$
- **Conclusion:** Image-width variance alone fails below $\sim 100\text{ mas}$ at $G = 18$, making astrometric-photometric VIM modeling essential in the $10\text{–}100\text{ mas}$ sub-resolution regime.

---

## 4. Quickstart & Reproduction

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt

# Run Track 4 v1 pipeline (queries Gaia DR4 TAP/DataLink if not cached)
PYTHONPATH=src python src/project4_quasars/run_project4.py

# Run Track 4 v2 Bayesian + DRW calibration
PYTHONPATH=src python src/project4_quasars/track4_v2_bayesian.py

# Run companion G=18 image-width feasibility check (offline)
python src/project4_quasars/brief16_qso_width.py
```
