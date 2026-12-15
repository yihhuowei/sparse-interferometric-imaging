"""Earth-rotation synthesis for a toy 230 GHz VLBI array.

Station positions are approximate public site coordinates of millimetre telescopes of the
kind used by the Event Horizon Telescope. They are rounded and only meant to give
a realistic, very sparse (u, v) coverage, not an accurate reproduction of any campaign.
"""
import numpy as np

EARTH_R = 6.371e6               # m
WAVELENGTH = 1.3e-3             # m (230 GHz)
UAS = np.pi / 180 / 3600 / 1e6  # one micro-arcsecond in radians

STATIONS = {  # name: (latitude deg, east longitude deg)
    "MaunaKea": (19.82, -155.48),
    "Arizona": (32.70, -109.89),
    "Mexico": (18.99, -97.31),
    "Chile": (-23.03, -67.75),
    "Spain": (37.07, -3.39),
    "France": (44.63, 5.91),
    "SouthPole": (-89.99, 0.0),
    "Greenland": (76.53, -68.69),
}


def ecef(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return EARTH_R * np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def uv_coverage(dec_deg=12.39, n_times=48, min_elev_deg=10.0, stations=STATIONS):
    """Return dict with u, v (wavelengths), station index pairs (i, j) and time index for
    every baseline sample at which both stations see the source above min_elev."""
    names = list(stations)
    pos = np.array([ecef(*stations[s]) for s in names])
    lat = np.radians([stations[s][0] for s in names])
    lon = np.radians([stations[s][1] for s in names])
    dec = np.radians(dec_deg)
    U, V, I, J, T = [], [], [], [], []
    for ti, gha in enumerate(np.linspace(0, 2 * np.pi, n_times, endpoint=False)):
        h = gha + lon  # local hour angle
        elev = np.arcsin(np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(h))
        up = elev > np.radians(min_elev_deg)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if not (up[i] and up[j]):
                    continue
                bx, by, bz = (pos[j] - pos[i]) / WAVELENGTH
                U.append(np.sin(gha) * bx + np.cos(gha) * by)
                V.append(-np.sin(dec) * np.cos(gha) * bx + np.sin(dec) * np.sin(gha) * by + np.cos(dec) * bz)
                I.append(i)
                J.append(j)
                T.append(ti)
    return dict(u=np.array(U), v=np.array(V), i=np.array(I), j=np.array(J), t=np.array(T), names=names)
