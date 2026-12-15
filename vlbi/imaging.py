"""Forward model and regularized maximum-likelihood (RML) imaging.

Forward model: V_k = sum_p I_p exp(-2 pi i (u_k l_p + v_k m_p)) + noise.

Two data products are supported:
* complex visibilities (needs perfect phase calibration);
* visibility amplitudes + closure phases, which are immune to station-based phase errors
  (closure phase on a triangle a-b-c: arg V_ab + arg V_bc + arg V_ca).

Regularisers: total variation (smoothed), maximum entropy relative to a Gaussian prior
image, and a total-flux constraint. The image is parameterised as I = softplus(z) so it
stays non-negative. Optimisation uses torch L-BFGS.
"""
import itertools

import numpy as np
import torch

from .array import UAS
from .sky import grid

torch.set_default_dtype(torch.float64)


class Forward:
    def __init__(self, u, v, npix=64, pix_uas=2.0):
        x, y = grid(npix, pix_uas)
        l, m = x.ravel() * UAS, y.ravel() * UAS
        self.A = np.exp(-2j * np.pi * (np.outer(u, l) + np.outer(v, m)))
        self.At = torch.tensor(self.A)
        self.npix = npix

    def __call__(self, img):
        return self.A @ np.asarray(img).ravel()

    def torch(self, img_t):
        return self.At @ img_t.reshape(-1).to(torch.complex128)

    def dirty(self, vis, flux):
        d = np.real(self.A.conj().T @ vis).reshape(self.npix, self.npix)
        return d * flux / d.sum()


def closure_triangles(i, j, t):
    """All closure triangles (k_ab, k_bc, k_ac) of baseline indices sharing a time stamp,
    using a non-redundant set: every triangle that contains station 0 of that time."""
    tri = []
    for ti in np.unique(t):
        idx = np.where(t == ti)[0]
        lookup = {(i[k], j[k]): k for k in idx}
        sts = sorted(set(i[idx]) | set(j[idx]))
        if len(sts) < 3:
            continue
        ref = sts[0]
        for b, c in itertools.combinations(sts[1:], 2):
            if (ref, b) in lookup and (b, c) in lookup and (ref, c) in lookup:
                tri.append((lookup[(ref, b)], lookup[(b, c)], lookup[(ref, c)]))
    return np.array(tri, int)


def gaussian_prior(npix, pix_uas, fwhm_uas, flux):
    x, y = grid(npix, pix_uas)
    g = np.exp(-0.5 * (x**2 + y**2) / (fwhm_uas / 2.355) ** 2)
    return flux * g / g.sum()


def rml(fwd, data, sigma, flux, mode="complex", tri=None, w_tv=1.0, w_mem=1.0, prior=None,
        mask=None, iters=300, init=None):
    """Return the RML image. data = complex visibilities (only the entries that are fitted).
    mask: optional boolean image; pixels where mask is False are forced to zero."""
    n = fwd.npix
    prior_t = torch.tensor(prior.ravel() if prior is not None else np.full(n * n, flux / n**2))
    z0 = np.log(np.expm1(np.maximum(init if init is not None else prior_t.numpy().reshape(n, n), 1e-12)))
    z = torch.tensor(z0.ravel(), requires_grad=True)
    keep = torch.tensor(np.ones(n * n) if mask is None else mask.ravel().astype(float))
    d = torch.tensor(data)
    s = torch.tensor(sigma)
    if mode == "closure":
        amp = d.abs()
        cp = torch.angle(d[tri[:, 0]]) + torch.angle(d[tri[:, 1]]) - torch.angle(d[tri[:, 2]])
        # closure-phase noise (small-noise approximation): sum of the three phase variances
        s_cp = torch.sqrt(sum((s[tri[:, k]] / amp[tri[:, k]].clamp_min(1e-6)) ** 2 for k in range(3)))

    def image():
        return torch.nn.functional.softplus(z) * keep

    def loss_fn():
        img = image()
        V = fwd.torch(img)
        if mode == "complex":
            chi = torch.sum(torch.abs(V - d) ** 2 / s**2) / (2 * len(d))  # half the reduced chi^2
        else:
            chi_a = torch.mean((V.abs() - amp) ** 2 / s**2)
            cpm = torch.angle(V[tri[:, 0]]) + torch.angle(V[tri[:, 1]]) - torch.angle(V[tri[:, 2]])
            chi_c = torch.mean(2 * (1 - torch.cos(cpm - cp)) / s_cp**2)
            chi = chi_a + chi_c
        im2 = img.reshape(n, n)
        tv = torch.sum(torch.sqrt((im2[1:, :-1] - im2[:-1, :-1]) ** 2 + (im2[:-1, 1:] - im2[:-1, :-1]) ** 2 + 1e-12)) / flux
        pi = img / img.sum()
        mem = torch.sum(pi * torch.log((pi + 1e-12) / (prior_t / prior_t.sum() + 1e-12)))
        fluxpen = ((img.sum() - flux) / flux) ** 2
        return chi + w_tv * tv + w_mem * mem + 100 * fluxpen

    opt = torch.optim.LBFGS([z], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-9, tolerance_change=1e-12)

    def closure():
        opt.zero_grad()
        L = loss_fn()
        L.backward()
        return L

    opt.step(closure)
    return image().detach().numpy().reshape(n, n)


def chi2_complex(fwd_vis_pred, data, sigma):
    """Reduced chi^2 of complex visibilities with complex noise of total variance sigma^2
    (sigma^2 / 2 per real component): equals 1 on average for pure noise."""
    return float(np.mean(np.abs(fwd_vis_pred - data) ** 2 / sigma**2))


def nxcorr(a, b):
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    return float(np.mean(a * b))


def nxcorr_aligned(a, b):
    """Normalised cross-correlation maximised over circular shifts. Closure phases carry no
    absolute position information, so reconstructions are compared up to a translation."""
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    cc = np.real(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b)))) / a.size
    return float(cc.max())
