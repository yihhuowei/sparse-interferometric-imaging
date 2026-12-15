"""Regenerate every figure and number in the README (about 6 minutes on a laptop CPU)."""
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlbi.array import uv_coverage
from vlbi.imaging import Forward, chi2_complex, closure_triangles, gaussian_prior, nxcorr_aligned, rml
from vlbi.sky import add_knot, blur, crescent, grid

NPIX, PIX, FLUX, SIGMA = 64, 2.0, 0.6, 0.01
BLUR = 10.0  # compare images at half the nominal ~20 uas resolution
T0 = time.time()
OUT = {"npix": NPIX, "pix_uas": PIX, "flux_jy": FLUX, "sigma_jy": SIGMA, "compare_blur_uas": BLUR}


def noisy(vis, rng, sigma=SIGMA):
    return vis + sigma * (rng.standard_normal(vis.shape) + 1j * rng.standard_normal(vis.shape)) / np.sqrt(2)


def score(rec, truth):
    return nxcorr_aligned(blur(rec, PIX, BLUR), blur(truth, PIX, BLUR))


def main():
    cov = uv_coverage()
    n_vis = len(cov["u"])
    OUT["n_visibilities"] = n_vis
    OUT["max_baseline_glambda"] = float(np.hypot(cov["u"], cov["v"]).max() / 1e9)
    fwd = Forward(cov["u"], cov["v"], NPIX, PIX)
    tri = closure_triangles(cov["i"], cov["j"], cov["t"])
    OUT["n_closure_triangles"] = len(tri)
    prior = gaussian_prior(NPIX, PIX, 60.0, FLUX)
    sig = np.full(n_vis, SIGMA)
    truth = crescent(NPIX, PIX, flux=FLUX)
    rng = np.random.default_rng(2026)

    # 1. Reconstructions: calibrated vs station phase errors -----------------------
    vis = noisy(fwd(truth), rng)
    gph = rng.uniform(0, 2 * np.pi, (cov["t"].max() + 1, len(cov["names"])))
    vis_g = vis * np.exp(1j * (gph[cov["t"], cov["i"]] - gph[cov["t"], cov["j"]]))
    recs = {
        "dirty image": fwd.dirty(vis, FLUX),
        "RML, complex vis.": rml(fwd, vis, sig, FLUX, prior=prior, iters=500),
        "RML, complex vis.\n(station phase errors)": rml(fwd, vis_g, sig, FLUX, prior=prior, iters=500),
        "RML, closure phases + amp.\n(station phase errors)": rml(fwd, vis_g, sig, FLUX, mode="closure", tri=tri, prior=prior, iters=1000),
    }
    OUT["nxcorr"] = {k.replace("\n", " "): score(v, truth) for k, v in recs.items()}
    print("recon", OUT["nxcorr"], f"{time.time() - T0:.0f}s")

    # 2. Choosing the regularisation weight with held-out visibilities --------------
    ws = np.geomspace(0.003, 30, 9)
    folds = np.array_split(rng.permutation(n_vis), 5)
    cv, cv_se, err = [], [], []
    for w in ws:
        hold = []
        for f in folds:
            tr = np.setdiff1d(np.arange(n_vis), f)
            sub = Forward(cov["u"][tr], cov["v"][tr], NPIX, PIX)
            r = rml(sub, vis[tr], sig[tr], FLUX, prior=prior, w_tv=w, w_mem=w, iters=300)
            hold.append(chi2_complex(fwd(r)[f], vis[f], sig[f]))
        cv.append(float(np.mean(hold)))
        cv_se.append(float(np.std(hold) / np.sqrt(len(hold))))
        err.append(score(rml(fwd, vis, sig, FLUX, prior=prior, w_tv=w, w_mem=w, iters=300), truth))
        print("cv", w, cv[-1], err[-1], f"{time.time() - T0:.0f}s")
    i_min = int(np.argmin(cv))
    # one-standard-error rule: the strongest regularisation whose held-out chi^2 is within
    # one standard error of the minimum
    i_1se = max(i for i in range(len(ws)) if cv[i] <= cv[i_min] + cv_se[i_min])
    OUT["cv"] = {"weights": ws.tolist(), "heldout_chi2": cv, "heldout_chi2_se": cv_se, "nxcorr_full_data": err,
                 "w_min_cv": float(ws[i_min]), "w_1se": float(ws[i_1se]), "w_oracle": float(ws[int(np.argmax(err))]),
                 "nxcorr_at_w_min_cv": err[i_min], "nxcorr_at_w_1se": err[i_1se], "nxcorr_at_oracle": float(max(err))}

    # 3. Is a faint knot supported by data the image never saw? ---------------------
    knot_pos = (28.0, 20.0)
    x, y = grid(NPIX, PIX)
    mask = np.hypot(x - knot_pos[0], y - knot_pos[1]) > 8.0  # False inside the knot region
    fracs = [0.0, 0.01, 0.02, 0.03, 0.05]
    reps = 12
    delta_out, delta_in = {}, {}
    for frac in fracs:
        d_out, d_in = [], []
        for _ in range(reps):
            sky = add_knot(truth, PIX, knot_pos, frac=frac)[0] if frac > 0 else truth
            v = noisy(fwd(sky), rng)
            hold = rng.permutation(n_vis)[: n_vis // 5]
            tr = np.setdiff1d(np.arange(n_vis), hold)
            sub = Forward(cov["u"][tr], cov["v"][tr], NPIX, PIX)
            full = rml(sub, v[tr], sig[tr], FLUX, prior=prior, iters=300)
            masked = rml(sub, v[tr], sig[tr], FLUX, prior=prior, mask=mask, iters=300)
            d_out.append(chi2_complex(fwd(masked)[hold], v[hold], sig[hold]) - chi2_complex(fwd(full)[hold], v[hold], sig[hold]))
            d_in.append(chi2_complex(fwd(masked)[tr], v[tr], sig[tr]) - chi2_complex(fwd(full)[tr], v[tr], sig[tr]))
        delta_out[frac], delta_in[frac] = d_out, d_in
        print("knot", frac, np.mean(d_out), np.mean(d_in), f"{time.time() - T0:.0f}s")
    thr = float(np.quantile(delta_out[0.0], 0.95))
    OUT["knot_test"] = {
        "fractions": fracs, "reps": reps, "heldout_delta_chi2": {str(k): v for k, v in delta_out.items()},
        "insample_delta_chi2": {str(k): v for k, v in delta_in.items()},
        "threshold_95pct_of_null": thr,
        "detection_rate": {str(k): float(np.mean(np.array(v) > thr)) for k, v in delta_out.items()},
    }
    sky_demo = add_knot(truth, PIX, knot_pos, frac=0.03)[0]
    v_demo = noisy(fwd(sky_demo), rng)
    rec_demo = rml(fwd, v_demo, sig, FLUX, prior=prior, iters=500)
    OUT["runtime_s"] = round(time.time() - T0, 1)
    (ROOT / "results" / "summary.json").write_text(json.dumps(OUT, indent=2))

    # Figures --------------------------------------------------------------------
    ext = [-NPIX * PIX / 2, NPIX * PIX / 2, -NPIX * PIX / 2, NPIX * PIX / 2]
    fig, ax = plt.subplots(2, 3, figsize=(14, 9.4))
    ax = ax.ravel()
    ax[0].plot(cov["u"] / 1e9, cov["v"] / 1e9, "k.", ms=3)
    ax[0].plot(-cov["u"] / 1e9, -cov["v"] / 1e9, "k.", ms=3, alpha=0.4)
    ax[0].set(aspect="equal", xlabel=r"u (G$\lambda$)", ylabel=r"v (G$\lambda$)", title=f"(u,v) coverage, {len(cov['names'])} sites, {n_vis} vis.")
    ax[1].imshow(truth, origin="lower", extent=ext, cmap="afmhot")
    ax[1].set(title="truth", xlabel=r"$\mu$as")
    for a, (k, r) in zip(ax[2:], recs.items()):
        a.imshow(r, origin="lower", extent=ext, cmap="afmhot")
        a.set(title=f"{k}\nnxcorr = {OUT['nxcorr'][k.replace(chr(10), ' ')]:.3f}", xlabel=r"$\mu$as")
        a.title.set_fontsize(10)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "reconstructions.png", dpi=110)

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.3))
    ax[0].errorbar(ws, cv, yerr=cv_se, fmt="o-", color="C0", capsize=2, label="held-out $\\chi^2$ (5-fold)")
    ax[0].set(xscale="log", xlabel="regulariser weight (TV = MEM)", ylabel=r"held-out reduced $\chi^2$")
    ax0b = ax[0].twinx()
    ax0b.plot(ws, err, "s--", color="C3", label="nxcorr with truth")
    ax0b.set_ylabel("nxcorr with truth", color="C3")
    ax[0].axvline(OUT["cv"]["w_1se"], color="C0", ls=":", label="one-standard-error choice")
    ax[0].set_title("Choosing the regulariser from data alone")
    h0, l0 = ax[0].get_legend_handles_labels()
    h1, l1 = ax0b.get_legend_handles_labels()
    ax[0].legend(h0 + h1, l0 + l1, loc="center left", fontsize=8)
    pos = np.arange(len(fracs))
    ax[1].boxplot([delta_out[f] for f in fracs], positions=pos, widths=0.35)
    ax[1].boxplot([delta_in[f] for f in fracs], positions=pos + 0.4, widths=0.3,
                  boxprops=dict(color="gray"), medianprops=dict(color="gray"), whiskerprops=dict(color="gray"))
    ax[1].axhline(thr, color="C3", ls="--", lw=1, label="95% of the no-knot null")
    ax[1].set_xticks(pos + 0.2, [f"{int(100 * f)}%" for f in fracs])
    ax[1].set(xlabel="true knot flux fraction", ylabel=r"$\Delta\chi^2$ (knot masked $-$ knot allowed)",
              title="Faint-knot test (black: held-out vis., gray: fitted vis.)")
    ax[1].legend(fontsize=8)
    ax[2].imshow(rec_demo, origin="lower", extent=ext, cmap="afmhot")
    ax[2].add_patch(plt.Circle(knot_pos, 8.0, fill=False, color="c", ls="--"))
    ax[2].set(title="RML image, sky with a 3% knot\n(dashed circle = region masked in the test)", xlabel=r"$\mu$as")
    ax[2].title.set_fontsize(10)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "validation_and_knot_test.png", dpi=130)
    print(json.dumps(OUT, indent=1)[:5000])


if __name__ == "__main__":
    main()
