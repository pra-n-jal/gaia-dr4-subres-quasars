# Track 4: Sub-Resolution Inference of Dual and Lensed Quasars from Time-Resolved Astrometric and Photometric Measurements

## 1. Scientific Motivation
Two unresolved point sources at positions $x_1, x_2$ with time-varying fluxes $F_1(t), F_2(t)$ produce a combined photocentre (Variability-Induced Mover, VIM):
$$x(t) = \frac{F_1(t)x_1 + F_2(t)x_2}{F_1(t) + F_2(t)}$$
Even when the angular separation $|x_1 - x_2| \sim 10\text{--}300\text{ mas}$ is below Gaia's spatial resolution, independent flux variability drives a correlated astrometric shift $\Delta x(t)$ proportional to the flux ratio change.

## 2. Pipeline Architecture
1. **Sample Selection**: Query `gaiadr4.qso_candidates` and `gaiadr4.vari_agn` for sources with elevated `ruwe > 1.25` or `astrometric_excess_noise_sig > 2`, plus `gaiadr4.gaia_crf4` control quasars.
2. **DataLink Epoch Retrieval**: Fetch `EPOCH_ASTROMETRY` and `EPOCH_PHOTOMETRY` (G, BP, RP) for candidate and control quasars.
3. **VIM & Joint Covariance Modeling**:
   - Compute astrometric-photometric slope $\frac{dx}{dG}$ and lagged cross-correlation (which separates **lensed quasars** with time delay $\Delta t$ from **uncorrelated dual AGN** and **star-QSO blends**).
   - Compute chromaticity $\Delta(BP-RP)$ vs $\Delta G$ (bluer-when-brighter single AGN vs color-shifting star-QSO blend).
4. **4-Class Disambiguation**: Classify into Dual AGN, Lensed QSO, Star-QSO Blend, and Single Variable QSO, ranking top sub-resolution candidates.
