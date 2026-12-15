"""Synthetic sky models on an npix x npix grid (pixel size in micro-arcseconds)."""
import numpy as np


def grid(npix=64, pix_uas=2.0):
    c = (np.arange(npix) - npix / 2 + 0.5) * pix_uas
    return np.meshgrid(c, c, indexing="xy")


def crescent(npix=64, pix_uas=2.0, diameter=42.0, width=6.0, asym=0.6, pa_deg=200.0, flux=0.6):
    """Thick ring with a brightness asymmetry, similar in size to the M87* ring."""
    x, y = grid(npix, pix_uas)
    r = np.hypot(x, y)
    ring = np.exp(-0.5 * ((r - diameter / 2) / (width / 2.355)) ** 2)
    ang = np.arctan2(y, x) - np.radians(pa_deg)
    img = ring * (1 + asym * np.cos(ang))
    return flux * img / img.sum()


def add_knot(img, pix_uas=2.0, pos_uas=(28.0, 20.0), fwhm=6.0, frac=0.03):
    """Add a faint compact Gaussian component carrying `frac` of the total flux."""
    x, y = grid(img.shape[0], pix_uas)
    g = np.exp(-0.5 * ((x - pos_uas[0]) ** 2 + (y - pos_uas[1]) ** 2) / (fwhm / 2.355) ** 2)
    return img + frac * img.sum() * g / g.sum(), g / g.max()


def blur(img, pix_uas, fwhm_uas):
    """Circular Gaussian blur via FFT, for comparing reconstructions at a fixed resolution."""
    n = img.shape[0]
    f = np.fft.fftfreq(n, d=pix_uas)
    FX, FY = np.meshgrid(f, f, indexing="xy")
    s = fwhm_uas / 2.355
    return np.real(np.fft.ifft2(np.fft.fft2(img) * np.exp(-2 * np.pi**2 * s**2 * (FX**2 + FY**2))))
