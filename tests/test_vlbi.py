import numpy as np

from vlbi.array import uv_coverage
from vlbi.imaging import Forward, chi2_complex, closure_triangles, gaussian_prior, nxcorr_aligned, rml
from vlbi.sky import blur, crescent


def small_setup(npix=24, pix=5.0):
    cov = uv_coverage(n_times=12)
    return cov, Forward(cov["u"], cov["v"], npix, pix)


def test_coverage_has_unique_baselines_and_physical_lengths():
    cov = uv_coverage()
    assert len(cov["u"]) > 100
    assert np.all(cov["i"] < cov["j"])
    # longest baseline shorter than an Earth diameter in wavelengths
    assert np.hypot(cov["u"], cov["v"]).max() < 2 * 6.371e6 / 1.3e-3


def test_dirty_image_is_adjoint_of_forward_model():
    cov, fwd = small_setup()
    rng = np.random.default_rng(0)
    img = rng.random((fwd.npix, fwd.npix))
    vis = rng.standard_normal(len(cov["u"])) + 1j * rng.standard_normal(len(cov["u"]))
    lhs = np.vdot(vis, fwd(img))                      # <V, A x>
    rhs = np.vdot(fwd.A.conj().T @ vis, img.ravel())  # <A^H V, x>
    assert np.isclose(lhs, rhs)


def test_zero_baseline_visibility_is_total_flux():
    fwd = Forward(np.array([0.0]), np.array([0.0]), 16, 4.0)
    img = crescent(16, 4.0, flux=0.7)
    assert np.isclose(fwd(img)[0], 0.7)


def closure_phasors(vis, tri):
    ab, bc, ac = tri.T
    phase = np.angle(vis[ab] * vis[bc] * np.conj(vis[ac]))
    return np.exp(1j * phase)


def test_closure_phases_ignore_station_phase_errors():
    cov, fwd = small_setup()
    tri = closure_triangles(cov["i"], cov["j"], cov["t"])
    assert len(tri) > 0
    vis = fwd(crescent(fwd.npix, 5.0))
    rng = np.random.default_rng(1)
    g = rng.uniform(0, 2 * np.pi, (cov["t"].max() + 1, len(cov["names"])))
    vis_g = vis * np.exp(1j * (g[cov["t"], cov["i"]] - g[cov["t"], cov["j"]]))

    assert np.allclose(closure_phasors(vis, tri), closure_phasors(vis_g, tri))
    assert np.allclose(np.abs(vis), np.abs(vis_g))
    assert not np.allclose(vis, vis_g)


def test_closure_phase_noise_covariance():
    from experiments.run_all import noisy

    cov, _ = small_setup()
    tri = closure_triangles(cov["i"], cov["j"], cov["t"])
    sigma = 0.05
    incidence = np.zeros((len(tri), len(cov["u"])))
    incidence[np.arange(len(tri))[:, None], tri] = (1, 1, -1)
    # Unit point source: diagonal 0.00375, shared baseline +/-0.00125 rad^2.
    expected = (sigma**2 / 2) * (incidence @ incidence.T)

    vis = noisy(np.ones((20_000, len(cov["u"]))), np.random.default_rng(0), sigma)
    phases = np.angle(closure_phasors(vis.T, tri))
    measured = np.cov(phases)
    assert np.isclose(measured.trace(), expected.trace(), rtol=0.01)
    pairs = np.triu_indices(len(tri), k=1)
    for sign in (-1, 1):
        mask = sign * expected[pairs] > 0
        values = measured[pairs][mask]
        assert values.size and np.all(sign * values > 0)
        assert np.isclose(values.mean(), expected[pairs][mask].mean(), rtol=0.03)


def test_closure_phases_ignore_translation_but_detect_half_turn():
    cov, fwd = small_setup()
    tri = closure_triangles(cov["i"], cov["j"], cov["t"])
    img = crescent(fwd.npix, 5.0)
    # Avoid wrapping flux across the field on non-grid Fourier samples.
    img[-2:, :] = 0
    img[:, :3] = 0
    vis = fwd(img)
    cp = closure_phasors(vis, tri)

    shifted = fwd(np.roll(img, (2, -3), axis=(0, 1)))
    assert not np.allclose(shifted, vis)
    assert np.allclose(np.abs(shifted), np.abs(vis))
    assert np.allclose(closure_phasors(shifted, tri), cp)

    rotated = fwd(img[::-1, ::-1])
    rotated_cp = closure_phasors(rotated, tri)
    assert np.allclose(np.abs(rotated), np.abs(vis))
    assert np.allclose(rotated_cp, cp.conj())
    assert not np.allclose(rotated_cp, cp)


def test_nxcorr_aligned_is_shift_invariant():
    img = crescent(32, 4.0)
    assert np.isclose(nxcorr_aligned(img, np.roll(img, (5, -3), axis=(0, 1))), 1.0)


def test_chi2_of_pure_noise_is_about_one():
    rng = np.random.default_rng(2)
    sigma = 0.1
    n = 20000
    noise = sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    assert abs(chi2_complex(np.zeros(n), noise, np.full(n, sigma)) - 1) < 0.03


def test_rml_beats_dirty_image_on_small_problem():
    cov, fwd = small_setup()
    truth = crescent(fwd.npix, 5.0, diameter=50, width=12, flux=0.6)
    rng = np.random.default_rng(3)
    sig = np.full(len(cov["u"]), 0.01)
    vis = fwd(truth) + 0.01 * (rng.standard_normal(len(sig)) + 1j * rng.standard_normal(len(sig))) / np.sqrt(2)
    prior = gaussian_prior(fwd.npix, 5.0, 60.0, 0.6)
    rec = rml(fwd, vis, sig, 0.6, prior=prior, iters=200)
    assert rec.min() >= 0 and abs(rec.sum() - 0.6) < 0.03
    score = lambda a: nxcorr_aligned(blur(a, 5.0, 10.0), blur(truth, 5.0, 10.0))
    assert score(rec) > score(fwd.dirty(vis, 0.6))
