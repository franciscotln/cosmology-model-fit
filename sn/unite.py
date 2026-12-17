from numba import njit
import numpy as np
from scipy.constants import c as c0
from scipy.linalg import cho_factor
from interpolator import interp_hermite
from solve_triangular import solve_triangular
from y2026unite.data import get_data

legend, z_HD, z_hel, mu_vals, covmat = get_data()

cho = cho_factor(covmat, lower=True)[0]

H0 = 70.0 # km/s/Mpc
c = c0 / 1000  # Speed of light (km/s)

z_grid = np.linspace(0, np.max(z_HD) + 0.1, num=3000)
dz = z_grid[1] - z_grid[0]


@njit
def Ode_z(z, w0, wa):
    return (1. + z)**(3 * (1. + w0 + wa)) * np.exp(-3 * wa * z / (1. + z))


@njit
def Hz(z, params):
    Om = params[1]
    Ol = 1. - Om
    return H0 * np.sqrt(Om * (1. + z)**3 + Ol)


@njit
def DM_z(params, z):
    dh_grid = c / Hz(z_grid, params)
    dh = (dh_grid[:-1] + dh_grid[1:]) / 2
    cum_dm = np.zeros(z_grid.size, dtype=np.float64)
    cum_dm[1:] = np.cumsum(dh * dz)
    return interp_hermite(z, z_grid, cum_dm, dh_grid)


@njit
def get_z_cosmo(params):
    # z_turn = 0.10563
    z_offset = 1e-03 * params[2] * np.where(z_HD <= 0.10563, 1, -1)
    return z_HD + z_offset


def mu_corr(params, DM_obs):
    # For plotting purposes only
    z_cosmo = get_z_cosmo(params)
    return 5.0 * np.log10(DM_z(params, z_cosmo) / DM_obs)


@njit
def theory_mu(mag_offset, DM):
    return mag_offset + 25.0 + 5 * np.log10((1.0 + z_hel) * DM)


@njit
def chi_squared(params):
    z_cosmo = get_z_cosmo(params)
    DM = DM_z(params, z_cosmo)

    delta = mu_vals - theory_mu(mag_offset=params[0], DM=DM)
    y = solve_triangular(cho, delta)
    return np.dot(y, y)


def log_likelihood(params):
    return -0.5 * chi_squared(params)


def main():
    from corner import quantile
    from getdist import plots, MCSamples
    import matplotlib.pyplot as plt
    from nautilus import Sampler, Prior
    from multiprocessing import Pool
    from sn.plotting import plot_predictions, plot_residuals

    prior = Prior()
    prior.add_parameter("dM", dist=(-1.0, +1.0))
    prior.add_parameter("om", dist=(0.0, 0.8))
    prior.add_parameter("dz_1000", dist=(-1.5, 1.5)) # 1000 x Δz

    with Pool(6) as pool:
        sampler = Sampler(prior, log_likelihood, n_live=6_000, pool=pool, seed=42, pass_dict=False)
        sampler.run(verbose=True)

    samples, log_w, log_l = sampler.posterior()
    weights = np.exp(log_w)
    one_sigma_ci = [0.159, 0.5, 0.841]

    labels = ["ΔM", "Ω_m", "1000 Δz"]
    gd_samples = MCSamples(
        samples=samples,
        weights=weights,
        names=prior.keys,
        labels=labels,
    )

    for index, name in enumerate(prior.keys):
        lower, median, upper = quantile(samples[:, index], one_sigma_ci, weights=weights)
        print(f"{name}: {median:.4g} +{upper - median:.3g} -{median - lower:.3g}")

    index_MAP = np.argmax(log_l)
    best_fit = samples[index_MAP]
    print(f"χ2 (MAP): {chi_squared(best_fit):.2f}")
    print(f"Log evidence: {sampler.log_z:.1f}")
    print(f"DOF: {len(z_HD) - len(prior.keys)}")

    DM_best = DM_z(best_fit, z_HD)
    mu_pred = theory_mu(mag_offset=best_fit[0], DM=DM_best)
    mu_corrected = mu_vals - mu_corr(best_fit, DM_best)
    residuals = mu_corrected - mu_pred
    mu_std = np.sqrt(np.diag(covmat))

    plots.get_subplot_plotter().triangle_plot(
        roots=gd_samples,
        params=prior.keys,
        title_limit=1,
        contour_colors=["C0"],
    )
    plt.show()

    plot_predictions(
        legend=legend,
        x=z_HD,
        y=mu_corrected,
        y_err=mu_std,
        y_model=mu_pred,
        label=f"$Ω_m$={best_fit[1]:.3f}",
        x_scale="log",
    )
    plot_residuals(z_values=z_HD, residuals=residuals, y_err=mu_std, bins=60)


if __name__ == "__main__":
    main()


# ********************************
# Data set: DESY5 + Pantheon
# z range: 0.02331 - 1.54901
# Sample size: 2566
# ********************************


# ----------- Flat ΛCDM -----------
# ΔM = -0.0029 ± 0.0070 mag
# Ωm = 0.311 +0.012 -0.012
# χ2 (MAP): 2535.03
# Log evidence: -1276.3
# DOF: 2564
# ---------------------------------


# ----------- Flat ΛCDM -----------
# Z offset step correction in SNe observed redshifts
# turning point z <= 0.10563 positive z > 0.10563 negative
# z_cosmo = z_cmb ± Δz

# 1000 Δz = 0.28 ± 0.15 (prior ~ U[-1.5, 1.5])
# ΔM = -0.0109 ± 0.0082 mag
# Ωm = 0.299 ± 0.013
# χ2 (MAP): 2531.46
# Log evidence: -1276.6
# DOF: 2563
# ---------------------------------


# ----------- Flat wCDM -----------
# w = -0.754 +0.10 -0.11 (prior ~ U[-3, -0.4])
# ΔM = 0.011 +0.009 -0.009
# Ωm = 0.194 +0.063 -0.076
# χ2 (MAP): 2530.51
# Log evidence: -1276.1
# DOF: 2563
# ---------------------------------


# ---------- Flat w0waCDM ---------
# w0: -0.7898 +0.0983 -0.102 (prior ~ U[-3, -0.4])
# wa: -0.7772 +0.964 -1.32 (prior ~ U[-3, 2])
# ΔM: 0.01344 +0.0105 -0.0104
# Ωm: 0.2945 +0.0724 -0.138
# χ2 (MAP): 2530.48
# Log evidence: -1276.8
# DOF: 2562
# ---------------------------------
