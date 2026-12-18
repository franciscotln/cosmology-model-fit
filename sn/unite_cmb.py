from numba import njit
import numpy as np
from scipy.linalg import cho_factor
from interpolator import interp_hermite
from solve_triangular import solve_triangular
from y2026unite.data import get_data
import cmb.data_spt_planck_act_compression as cmb

c = cmb.c_km_per_s
Orh2 = cmb.Or_h2
Onuh2 = cmb.Omnu_h2

sn_legend, z_HD, z_hel, mu_vals, cov_matrix_sn = get_data()
cho_sn = cho_factor(cov_matrix_sn, lower=True)[0]

z_grid = np.linspace(0, np.max(z_HD) + 0.1, num=4000)
dz = z_grid[1] - z_grid[0]


@njit
def H_z(z, theta):
    h, Obh2, Och2 = theta[1], theta[2], theta[3]
    zp1 = 1.0 + z

    radiation_term = Orh2 * zp1**4
    matter_term = (Obh2 + Och2) * zp1**3
    neutrino_term = Onuh2 * cmb.Omnu_z(z)
    dark_energy_term = h**2 - Orh2 - Onuh2 - Obh2 - Och2

    return 100 * np.sqrt(radiation_term + matter_term + neutrino_term + dark_energy_term)


cmb.set_HZ(H_z)


@njit
def DM_grid(theta):
    dh_grid = c / H_z(z_grid, theta)
    dh = (dh_grid[:-1] + dh_grid[1:]) / 2
    cum_dm = np.zeros(z_grid.size, dtype=np.float64)
    cum_dm[1:] = np.cumsum(dh * dz)
    return cum_dm, dh_grid


@njit
def DM_z(z, DM_interp):
    return interp_hermite(z, z_grid, *DM_interp)


@njit
def get_z_cosmo(params):
    z_offset = 1e-03 * params[4] * np.where(z_HD <= 0.10563, 1, -1)
    return z_HD + z_offset


def mu_corr(params, DM_inter):
    # For plotting purposes only
    z_cosmo = get_z_cosmo(params)
    return 5.0 * np.log10(DM_z(z_cosmo, DM_inter) / DM_z(z_HD, DM_inter))


@njit
def theory_mu(params, DM):
    return params[0] + 25 + 5 * np.log10((1.0 + z_hel) * DM)


@njit
def chi2_sn(params):
    z_cosmo = get_z_cosmo(params)
    DM_inter = DM_grid(params)
    DM = DM_z(z_cosmo, DM_inter)

    delta = mu_vals - theory_mu(params, DM)
    y = solve_triangular(cho_sn, delta)
    return np.dot(y, y)


@njit
def chi_squared(params):
    return cmb.chi2(params[2], params[3], params) + chi2_sn(params)


def log_likelihood(params):
    return -0.5 * chi_squared(params)


def main():
    from getdist import plots, MCSamples
    import matplotlib.pyplot as plt
    from nautilus import Sampler, Prior
    from multiprocessing import Pool
    from sn.plotting import plot_predictions, plot_residuals

    prior = Prior()
    prior.add_parameter("dM", dist=(-0.7, +0.7))  # mag
    prior.add_parameter("h", dist=(0.55, 0.75))  # km/s/Mpc
    prior.add_parameter("obh2", dist=(0.01, 0.03))
    prior.add_parameter("och2", dist=(0.01, 0.25))
    prior.add_parameter("dz_1000", dist=(-1.5, 1.5))  # 1000 x Δz

    with Pool(6) as pool:
        sampler = Sampler(prior, log_likelihood, n_live=5_000, pool=pool, seed=42, pass_dict=False)
        sampler.run(verbose=True)

    samples, log_w, log_l = sampler.posterior()

    labels = ["ΔM", "h", "Ω_b h^2", "Ω_c h^2", "1000 Δz"]
    gd_samples = MCSamples(samples=samples, weights=np.exp(log_w), names=prior.keys, labels=labels)
    gd_samples.addDerived(gd_samples["obh2"] + gd_samples["och2"] + Onuh2, name="omh2", label="ω_m")
    gd_samples.addDerived(gd_samples["omh2"] / gd_samples["h"] ** 2, name="om", label="Ω_m")
    gd_samples.updateBaseStatistics()

    for name in gd_samples.getParamNames().names:
        print(gd_samples.getInlineLatex(name, limit=1))

    dof = len(z_HD) + len(cmb.DISTANCE_PRIORS) - len(prior.keys)
    index_MAP = np.argmax(log_l)
    best_fit = samples[index_MAP]
    print(f"χ2 (MAP): {chi_squared(best_fit):.2f}")
    print(f"Log evidence: {sampler.log_z:.1f}")
    print(f"DOF: {dof}")

    dm_inter = DM_grid(best_fit)
    mu_pred = theory_mu(best_fit, DM_z(z_HD, dm_inter))
    mu_corrected = mu_vals - mu_corr(best_fit, dm_inter)
    residuals = mu_corrected - mu_pred
    mu_std = np.sqrt(np.diag(cov_matrix_sn))

    plots.get_subplot_plotter().triangle_plot(
        roots=gd_samples,
        params=["h", "om", "dz_1000"],
        title_limit=1,
        contour_colors=["C0"],
    )
    plt.show()

    plot_predictions(
        legend=sn_legend,
        x=z_HD,
        y=mu_corrected,
        y_err=mu_std,
        y_model=mu_pred,
        label=f"$Ω_m$={gd_samples.mean('om'):.3f}",
        x_scale="log",
    )
    plot_residuals(z_values=z_HD, residuals=residuals, y_err=mu_std, bins=60)


if __name__ == "__main__":
    main()

# ********************************
# Data set: DESY5 + Pantheon
# z range: 0.02331 - 1.54901
# Sample size: 2566
# CMB: SPT + Planck + ACT
# ********************************


# ----------- Flat ΛCDM -----------
# ΔM = -0.0858 ± 0.0093 mag
# h = 0.6728 ± 0.0035
# Ωm = 0.3161 ± 0.0050
# ωm = 0.14310 ± 0.00084
# Ωb h^2 = 0.022408 ± 0.000093
# Ωc h^2 = 0.12005 ± 0.00085
# χ2 (MAP): 2535.38
# Log evidence: -1286.6
# DOF: 2565
# ---------------------------------


# ----------- Flat ΛCDM -----------
# Z offset step correction in SNe observed redshifts
# turning point z <= 0.10563 positive z > 0.10563 negative
# z_cosmo = z_cmb ± Δz

# ΔM = -0.0844 ± 0.0094 mag
# h = 0.6739 ± 0.0036
# Ωm = 0.3146 ± 0.0051
# ωm = 0.14285 ± 0.00085
# Ωb h^2 = 0.022418 ± 0.000094
# Ωc h^2 = 0.11979 ± 0.00087
# 1000 Δz = 0.20 ± 0.14 (prior ~U(-1.5, 1.5))
# χ2 (MAP): 2533.31
# Log evidence: -1287.8
# DOF: 2564
# ---------------------------------


# ----------- Flat wCDM -----------
# ΔM = -0.084 ± 0.012 mag
# h = 0.6739 ± 0.0056
# Ωb h^2 = 0.022404 ± 0.000095
# Ωc h^2 = 0.12014 ± 0.00094
# ωm = 0.14319 ± 0.00091
# Ωm = 0.3154 ± 0.0060
# w = -1.005 ± 0.020 (prior ~U(-2.0, 0.0))
# χ2 (MAP): 2535.35
# Log evidence: -1290.3
# DOF: 2564
# ---------------------------------
