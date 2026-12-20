# Imaging a black-hole-like ring from a sparse VLBI array

> **AI-assisted self-study reproduction.** Most of the code, figures and text here were written by AI coding assistants (Claude and Codex) as a learning exercise. It reproduces published results on a small scale and is not independent research.

A self-contained toy version of the imaging problem behind Event Horizon Telescope–style observations. A handful of radio dishes spread over the Earth measure only a few hundred Fourier components (visibilities) of a ~40 µas image. The image has to be recovered by **regularised maximum likelihood (RML)**: an optimisation over pixel values that balances data fit against image priors, instead of inverting the Fourier transform.

The repository simulates the whole chain and asks three questions:

1. How much does RML gain over the dirty image (the naive inverse)?
2. What happens when station phases are uncalibrated, and do **closure phases** fix it?
3. Can the regularisation strength, and the reality of a faint feature, be judged **from the data alone** using held-out visibilities, without looking at the truth?

## Setup

* **Array:** 8 mm-wavelength sites at approximate public coordinates (Hawaii, Arizona, Mexico, Chile, Spain, France, South Pole, Greenland), λ = 1.3 mm. The source is at declination +12.4°, observed over 24 h at a 10° elevation limit. This gives **284 visibilities**, a longest baseline of **8.4 Gλ** (≈ 25 µas nominal resolution), and **167 independent closure triangles**. The phase count across scans is **284 = 117 station-phase differences + 167 independent closure phases**.
* **Sky:** a 42 µas ring with a 60% brightness asymmetry, 0.6 Jy, on a 64 × 64 grid with 2 µas pixels. Thermal noise is σ = 10 mJy per complex visibility.
* **Imaging:** $I=\mathrm{softplus}(z)$ for positivity. The loss is χ² plus total variation, plus maximum entropy relative to a 60 µas Gaussian, plus a total-flux penalty. It is minimised with torch L-BFGS.
* **Score:** normalised cross-correlation with the truth after both are blurred to 10 µas, maximised over translations. Closure phases carry no absolute position.

## Results

![reconstructions](figures/reconstructions.png)

| reconstruction | data used | nxcorr |
|---|---|---|
| dirty image | calibrated complex visibilities | 0.772 |
| RML | calibrated complex visibilities | **0.999** |
| RML | complex visibilities with random station phases | 0.354 |
| RML | visibility amplitudes + closure phases (same corrupted data) | **0.991** |

With random per-station, per-scan phase errors, the complex visibilities are useless (0.35). Closure phases cancel those errors exactly, and with amplitudes they recover the ring almost as well as perfect calibration. The closure-only image has visibly more pixel-scale artefacts, because the closure-phase χ² is a harder, non-convex objective.

![validation and knot test](figures/validation_and_knot_test.png)

**Left: choosing the regulariser without the truth.** Five-fold cross-validation on the visibilities was run for TV = MEM weights from 0.003 to 30. The held-out reduced χ² is flat (≈ 1.23–1.24) up to weight 0.3, then rises sharply (1.41 at 0.95, 2.29 at 3, 18.8 at 30). The *one-standard-error rule* picks the strongest weight whose held-out χ² is within one standard error of the minimum: **w = 0.3**. That gives nxcorr 0.998, against a best possible 0.9985 over the grid (at w = 0.95). The plain minimum-CV choice (w = 0.0095) under-regularises: nxcorr 0.994. The held-out χ² stays above 1 because the held-out baselines are not exactly interpolated from the other 80%.

**Middle: is a faint knot real?** A compact component (6 µas FWHM, 34 µas from centre, just outside the ring) carrying 0–5% of the flux is added to the sky. For each of 12 noise and fold draws, two images are fit on 80% of the visibilities: one free, and one forced to zero inside an 8 µas circle around the knot. Their χ² on the held-out 20% is then compared. The detection threshold is the 95th percentile of the no-knot runs.

| knot flux | 0% | 1% | 2% | 3% | 5% |
|---|---|---|---|---|---|
| held-out Δχ² > threshold | 1/12 | 0/12 | 4/12 | 11/12 | 12/12 |

So, at this noise level and coverage, a knot holding ≥ 3% of the flux is supported by data the image never saw, and a 1% knot is not. The threshold is calibrated on the same 12 null runs, so the 1/12 in the 0% column is not an independent false-positive estimate. A proper test would use a separate null set, or a permutation test.

**Right:** the RML image of a sky with a 3% knot. The knot shows up as a faint smudge that would be easy to dismiss or over-interpret by eye. That is the point of testing it on held-out data.

## Code

```
vlbi/array.py           Earth-rotation (u,v) synthesis for a toy 8-station array
vlbi/sky.py             ring / knot models, Gaussian blur
vlbi/imaging.py         forward model, closure triangles, RML (TV + MEM + flux), chi^2, nxcorr
experiments/run_all.py  every number and figure in this README (~6 min on a laptop CPU)
tests/test_vlbi.py      adjointness of the forward model, zero-spacing flux, closure-phase
                        response to station errors, shifts and half-turns, shift-invariant score, chi^2 of pure noise,
                        RML beats the dirty image on a small problem
```

```bash
pip install -r requirements.txt
python -m pytest -q
python experiments/run_all.py
```

## Limitations

* At high signal-to-noise ratio, `rml` uses twice the small-noise variances for both amplitudes and closure phases because each component of the complex noise has variance $\sigma^2/2$. This halves both data weights relative to fixed regularizers without changing their ratio, and the diagonal closure loss also ignores correlations between triangles that share a baseline.

* The (u,v) coverage is a toy. Real arrays have elevation-dependent noise, missing scans, amplitude gain errors (closure amplitudes would handle those), polarisation, and time variability of the source.
* The images are 64 × 64 and use a dense Fourier matrix. Real pipelines use NUFFTs.
* The knot test uses one position and one size. Mapping the detection threshold against distance from the ring, and comparing the held-out test with a posterior-sampling method (for example a score-based or variational prior), would be the natural next step.

## References

1. Event Horizon Telescope Collaboration, *First M87 Event Horizon Telescope results. IV. Imaging the central supermassive black hole*, ApJL 875, L4 (2019).
2. K. L. Bouman et al., *Computational imaging for VLBI image reconstruction*, CVPR (2016).
3. A. A. Chael et al., *Interferometric imaging directly with closure phases and closure amplitudes*, ApJ 857, 23 (2018).
4. A. R. Thompson, J. M. Moran, G. W. Swenson, *Interferometry and Synthesis in Radio Astronomy*, 3rd ed., Springer (2017).
