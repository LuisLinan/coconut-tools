"""
Diagnostic of a COCONUT solution before using it as input of a heliospheric model.

A heliospheric model (EUHFORIA, ICARUS, ...) starts at a coupling sphere
(typically 21.5 Rsun = 0.1 AU) and assumes that no information travels back
into the corona. The COCONUT solution can therefore only be used if, on the
coupling sphere, the flow is outgoing and super-fast-magnetosonic, the Alfven
surface lies below the sphere, and the plasma values are physical.

This module reads a CFmesh file and:
- interpolates the solution onto the coupling sphere (same RBF method as
  ``create_boundary_fromcfmesh``),
- computes the radial sonic, Alfvenic and fast Mach numbers,
- estimates the Alfven and fast-magnetosonic surface radius in each direction,
- checks that the boundary electric field E = -v x B (the field a
  constrained-transport heliospheric model imposes at its inner boundary) is
  curl-free on the sphere, i.e. that it keeps Br steady (Faraday's law),
- checks that the flow is aligned with the field (v' // B), since the part
  of -v' x B that does not change Br is injected as such in the heliosphere,
- prints and writes a PASS / WARN / FAIL report,
- saves five figures:
    1. ``coupling_maps.png``: Vr, n, T, Br, M_A and M_f on the coupling sphere,
    2. ``critical_surfaces.png``: Alfven surface radius map and histogram of
       the sonic / Alfven / fast surface radii,
    3. ``radial_profiles.png``: Vr, M_A and M_f versus radius (median and
       spread over all cells),
    4. ``induction_check.png``: E_clt, E_lon, dBr/dt = -(curl E)_r, the
       relative rate eps = |dBr/dt| r / (Vr |B|), the angle between v' and B
       and a scatter of their tangential directions on the coupling sphere,
    5. ``boundary_origin.png``: correlation of r E'_clt and r E'_lon at each
       radius with the coupling-sphere value, and medians of |B_clt/B_r| and
       |V_clt/V_r| versus radius (where the boundary E field and a v / B
       misalignment come from).

Number density and temperature are given in the EUHFORIA convention
(rho = 0.5 mp n, P = n kB T), see ``coconut_tools.tools.units``.
Longitudes are those of the CFmesh frame (no rotation is applied).
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import cmocean as cm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from scipy.interpolate import RBFInterpolator

from coconut_tools.plot.plot_cfmesh_radial_profiles import _read_cfmesh_quantities
from coconut_tools.tools.logger_config import setup_logger
from coconut_tools.tools import units

logger = setup_logger(__name__)

R_1AU_RSUN = 215.0  # 1 AU in solar radii (EUHFORIA convention)

# Thresholds of the diagnostic. "range" checks only raise a WARN: they are
# typical solar wind values, not hard requirements of the heliospheric model.
DEFAULT_THRESHOLDS = {
    "vr_range_kms": (200.0, 1000.0),        # Vr at the coupling sphere
    "t_range_mk": (0.3, 4.0),               # T (EUHFORIA convention) at the coupling sphere
    "n_1au_range_cm3": (2.0, 20.0),         # proton density rho/mp scaled to 1 AU as r^-2
    "b_1au_range_nt": (1.0, 8.0),           # |Br| scaled to 1 AU as r^-2
    "nonradial_max": 0.3,                   # sqrt(Vt^2 + Vp^2) / Vr
    "nonradial_area_max": 0.05,             # area fraction allowed above nonradial_max
    "alfven_margin": 0.8,                   # WARN if max R_A > margin * r_coupling
    "induction_eps": 0.1,                   # eps = |dBr/dt| r / (Vr |B|) considered too large
    "induction_area_max": 0.10,             # area fraction allowed above induction_eps
    "induction_polar_cap_deg": 5.0,         # polar caps excluded (1/sin(clt) singularity)
    "alignment_ratio_max": 0.3,             # median sin(v',B) / median sin(r_hat,B): WARN above
    "alignment_ratio_fail": 0.5,            # FAIL above, in the 8-input mode only
}


def _spherical_grid(nb_th: int, nb_phi: int, eps: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return the (colatitude, longitude) grid used by ``create_boundary_fromcfmesh``.

    Args:
        nb_th (int): Number of colatitude points.
        nb_phi (int): Number of longitude points.
        eps (float): Offset from the poles and from 0 / 2pi [rad].

    Returns:
        Tuple[np.ndarray, np.ndarray]: 1D colatitude and longitude arrays [rad].
    """
    clt = np.linspace(eps, np.pi - eps, nb_th)
    lon = np.linspace(eps, 2.0 * np.pi - eps, nb_phi)
    return clt, lon


def _mach_numbers(data: Dict[str, np.ndarray], gamma: float) -> Dict[str, np.ndarray]:
    """Compute characteristic speeds and radial Mach numbers.

    The Mach numbers use the radial velocity: a cell with Vr < 0 has a
    negative Mach number and is counted as sub-critical.

    Args:
        data (Dict[str, np.ndarray]): Must contain rho [kg/m^3], pressure [Pa],
            vr [m/s] and br, bclt, blon [T].
        gamma (float): Adiabatic index.

    Returns:
        Dict[str, np.ndarray]: cs, va, cf [m/s] and ms, ma, mf (radial Mach numbers).
    """
    rho = np.maximum(data["rho"], 1e-40)
    bmag = np.sqrt(data["br"]**2 + data["bclt"]**2 + data["blon"]**2)
    cs = np.sqrt(gamma * np.maximum(data["pressure"], 0.0) / rho)
    va = bmag / np.sqrt(units.MU0 * rho)
    cf = np.sqrt(cs**2 + va**2)  # fast speed perpendicular to B (upper bound)
    vr = data["vr"]
    return {
        "cs": cs,
        "va": va,
        "cf": cf,
        "ms": vr / np.maximum(cs, 1e-30),
        "ma": vr / np.maximum(va, 1e-30),
        "mf": vr / np.maximum(cf, 1e-30),
    }


def _interpolate_on_sphere(
    data: Dict[str, np.ndarray],
    r_coupling: float,
    nb_th: int,
    nb_phi: int,
    eps: float,
    gamma: float,
    neighbors: int = 50,
) -> Dict[str, np.ndarray]:
    """Interpolate the CFmesh solution on the coupling sphere.

    Uses the cells in the shell 0.95 r_c < r < 1.05 r_c and a linear RBF,
    as ``create_boundary_fromcfmesh``.

    Args:
        data (Dict[str, np.ndarray]): Output of ``_read_cfmesh_quantities`` with rho added.
        r_coupling (float): Radius of the coupling sphere [Rsun].
        nb_th (int): Number of colatitude points.
        nb_phi (int): Number of longitude points.
        eps (float): Offset from the poles [rad].
        gamma (float): Adiabatic index.
        neighbors (int): Neighbour count for the RBF interpolator.

    Returns:
        Dict[str, np.ndarray]: 2D maps of shape (nb_th, nb_phi), plus clt, lon (1D, rad)
        and n_cells (number of cells in the shell).
    """
    shell = (data["r"] > 0.95 * r_coupling) & (data["r"] < 1.05 * r_coupling)
    n_cells = int(shell.sum())
    if n_cells < 10:
        raise ValueError(
            f"Only {n_cells} cells around r = {r_coupling:g} Rsun: "
            "the coupling sphere is outside the mesh."
        )

    keys = ["vr", "vclt", "vlon", "rho", "pressure", "br", "bclt", "blon"]
    coords = np.column_stack((data["x"][shell], data["y"][shell], data["z"][shell]))
    values = np.column_stack([data[k][shell] for k in keys])
    coords_unique, idx_unique = np.unique(coords, axis=0, return_index=True)

    clt, lon = _spherical_grid(nb_th, nb_phi, eps)
    clt2, lon2 = np.meshgrid(clt, lon, indexing="ij")
    grid = r_coupling * np.column_stack((
        (np.sin(clt2) * np.cos(lon2)).ravel(),
        (np.sin(clt2) * np.sin(lon2)).ravel(),
        np.cos(clt2).ravel(),
    ))

    interpolator = RBFInterpolator(
        coords_unique, values[idx_unique], kernel="linear",
        neighbors=min(neighbors, len(coords_unique)),
    )
    interp = interpolator(grid)

    maps = {k: interp[:, i].reshape(nb_th, nb_phi) for i, k in enumerate(keys)}
    maps.update({k: v.reshape(nb_th, nb_phi) for k, v in _mach_numbers(maps, gamma).items()})
    maps["n_euhforia"] = units.euhforia_number_density(maps["rho"])      # m^-3
    maps["t_euhforia"] = units.euhforia_temperature(maps["rho"], maps["pressure"])  # K
    maps["clt"] = clt
    maps["lon"] = lon
    maps["n_cells"] = n_cells
    return maps


def _electric_field(maps: Dict[str, np.ndarray], r_rsun: float,
                    omega_frame: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Tangential ideal electric field E' = -v' x B on a sphere.

    v' = v - Omega x r is the velocity in a frame rotating at ``omega_frame``
    about the z axis (Omega x r = Omega r sin(clt) lon_hat). With
    ``omega_frame = 0`` this is the CFmesh frame.

    Args:
        maps (Dict[str, np.ndarray]): Sphere maps (vr, vclt, vlon, br, bclt, blon in SI, clt in rad).
        r_rsun (float): Sphere radius [Rsun].
        omega_frame (float): Rotation rate of the frame [rad/s].

    Returns:
        Tuple[np.ndarray, np.ndarray]: E'_clt, E'_lon [V/m].
    """
    r_m = r_rsun * units.RSUN_M
    vr, vt = maps["vr"], maps["vclt"]
    vp = maps["vlon"] - omega_frame * r_m * np.sin(maps["clt"])[:, None]
    br, bt, bp = maps["br"], maps["bclt"], maps["blon"]
    e_clt = -(vp * br - vr * bp)
    e_lon = -(vr * bt - vt * br)
    return e_clt, e_lon


def _alignment(maps: Dict[str, np.ndarray], r_rsun: float, omega_frame: float = 0.0) -> Dict[str, object]:
    """Alignment of the flow v' = v - Omega x r with the magnetic field.

    In a steady ideal solution whose field lines are rooted in a boundary with
    E' = 0, E' = -v' x B vanishes everywhere, i.e. v' is parallel to B. The
    part of -v' x B that does not change Br is injected as such by a
    heliospheric model that imposes all eight boundary variables, so a
    misalignment goes straight into the heliosphere.

    Since B is nearly radial, the misalignment sin(v', B) is compared with the
    angle of B to the radial direction, sin(r_hat, B).

    Args:
        maps (Dict[str, np.ndarray]): Sphere maps (vr, vclt, vlon, br, bclt, blon in SI, clt in rad).
        r_rsun (float): Sphere radius [Rsun].
        omega_frame (float): Rotation rate of the frame [rad/s].

    Returns:
        Dict[str, object]: maps sin_vb, sin_rb, unit tangential components
        vh_clt, vh_lon (v') and bh_clt, bh_lon (sign(Br) B), and area-weighted
        correlations corr_clt, corr_lon between them (floats).
    """
    r_m = r_rsun * units.RSUN_M
    v = np.stack((maps["vr"], maps["vclt"],
                  maps["vlon"] - omega_frame * r_m * np.sin(maps["clt"])[:, None]))
    b = np.stack((maps["br"], maps["bclt"], maps["blon"]))
    vn = np.maximum(np.linalg.norm(v, axis=0), 1e-30)
    bn = np.maximum(np.linalg.norm(b, axis=0), 1e-40)
    sin_vb = np.linalg.norm(np.cross(v, b, axis=0), axis=0) / (vn * bn)
    sin_rb = np.hypot(b[1], b[2]) / bn
    sgn = np.where(b[0] >= 0, 1.0, -1.0)  # B points inward in negative sectors
    vh, bh = v / vn, sgn * b / bn

    w = np.broadcast_to(np.sin(maps["clt"])[:, None], sin_vb.shape)

    def corr(a: np.ndarray, c: np.ndarray) -> float:
        a = a - np.average(a, weights=w)
        c = c - np.average(c, weights=w)
        return float(np.average(a * c, weights=w)
                     / np.sqrt(np.average(a**2, weights=w) * np.average(c**2, weights=w)))

    return {
        "sin_vb": sin_vb, "sin_rb": sin_rb,
        "vh_clt": vh[1], "vh_lon": vh[2], "bh_clt": bh[1], "bh_lon": bh[2],
        "corr_clt": corr(vh[1], bh[1]), "corr_lon": corr(vh[2], bh[2]),
    }


def _induction_consistency(maps: Dict[str, np.ndarray], r_coupling: float,
                           omega_frame: float = 0.0) -> Dict[str, np.ndarray]:
    """Check that the boundary electric field is curl-free (steady Br).

    A heliospheric model with constrained transport drives its inner boundary
    with the tangential ideal electric field E = -v x B. By Faraday's law,
    the radial field then evolves as

        dBr/dt = -(curl E)_r = -1/(r sin(clt)) [d(sin(clt) E_lon)/dclt - dE_clt/dlon],

    which only involves tangential E and tangential derivatives on the sphere.
    For a steady solution (in the CFmesh frame) this must vanish; otherwise the
    boundary makes Br drift in the heliospheric model.

    The departure is measured by the dimensionless number

        eps = |dBr/dt| * (r / Vr) / |B|,

    i.e. the relative change of the field during one transit time r / Vr.

    Args:
        maps (Dict[str, np.ndarray]): Coupling sphere maps (vr, vclt, vlon, br,
            bclt, blon in SI, clt and lon in rad).
        r_coupling (float): Coupling radius [Rsun].
        omega_frame (float): Rotation rate of the frame in which the boundary
            is steady [rad/s]; 0 = CFmesh frame.

    Returns:
        Dict[str, np.ndarray]: e_clt, e_lon [V/m], dbr_dt [T/s] and eps (2D maps).
    """
    clt, lon = maps["clt"], maps["lon"]
    vr = maps["vr"]
    br, bt, bp = maps["br"], maps["bclt"], maps["blon"]
    e_clt, e_lon = _electric_field(maps, r_coupling, omega_frame)

    r_m = r_coupling * units.RSUN_M  # COCONUT length unit
    sin_clt = np.sin(clt)[:, None]
    d_theta = np.gradient(sin_clt * e_lon, clt, axis=0)
    d_phi = np.gradient(e_clt, lon, axis=1)
    curl_r = (d_theta - d_phi) / (r_m * sin_clt)
    dbr_dt = -curl_r

    bmag = np.sqrt(br**2 + bt**2 + bp**2)
    eps = np.abs(dbr_dt) * (r_m / np.maximum(np.abs(vr), 1.0)) / np.maximum(bmag, 1e-30)
    return {"e_clt": e_clt, "e_lon": e_lon, "dbr_dt": dbr_dt, "eps": eps}


def _critical_surface_radius(
    data: Dict[str, np.ndarray],
    mach: np.ndarray,
    nb_th: int,
    nb_phi: int,
    r_coupling: float,
) -> np.ndarray:
    """Outermost radius where the Mach number is <= 1, per angular bin.

    The cells are binned in (cos(colatitude), longitude), i.e. equal-area
    bins (no empty bins near the poles), and, in each bin, the
    largest radius of a sub-critical cell (mach <= 1) is kept. Cells beyond
    1.5 r_coupling are ignored (outer boundary effects). Bins without any
    sub-critical cell are NaN.

    Args:
        data (Dict[str, np.ndarray]): Cell data with r, clt, phi.
        mach (np.ndarray): Radial Mach number of each cell.
        nb_th (int): Number of colatitude bins.
        nb_phi (int): Number of longitude bins.
        r_coupling (float): Coupling radius [Rsun].

    Returns:
        np.ndarray: Radius map [Rsun] of shape (nb_th, nb_phi).
    """
    sub = (mach <= 1.0) & (data["r"] < 1.5 * r_coupling)
    mu = 0.5 * (1.0 - np.cos(data["clt"][sub]))  # 0 at north pole, 1 at south pole
    i_th = np.clip((mu * nb_th).astype(int), 0, nb_th - 1)
    i_ph = np.clip((data["phi"][sub] / (2.0 * np.pi) * nb_phi).astype(int), 0, nb_phi - 1)
    r_crit = np.full((nb_th, nb_phi), -np.inf)
    np.maximum.at(r_crit, (i_th, i_ph), data["r"][sub])
    r_crit[~np.isfinite(r_crit)] = np.nan
    return r_crit


def _area_fraction(mask: np.ndarray, clt: np.ndarray) -> float:
    """Fraction of the sphere area where ``mask`` is True (sin(clt) weighting)."""
    w = np.broadcast_to(np.sin(clt)[:, None], mask.shape)
    return float((w * mask).sum() / w.sum())


def _weighted_median(values: np.ndarray, clt: np.ndarray) -> float:
    """Area-weighted median of a map on the (clt, lon) grid."""
    w = np.broadcast_to(np.sin(clt)[:, None], values.shape).ravel()
    v = values.ravel()
    order = np.argsort(v)
    cw = np.cumsum(w[order])
    return float(v[order][np.searchsorted(cw, 0.5 * cw[-1])])


def _run_checks(
    maps: Dict[str, np.ndarray],
    r_alfven: np.ndarray,
    r_fast: np.ndarray,
    r_coupling: float,
    r_max_mesh: float,
    thresholds: Dict[str, object],
    induction: Dict[str, np.ndarray],
    alignment: Dict[str, object],
    eight_inputs: bool = True,
) -> List[Tuple[str, str, str, str]]:
    """Evaluate the coupling criteria.

    Args:
        maps, r_alfven, r_fast, r_coupling, r_max_mesh, thresholds, induction,
            alignment: see ``diagnose_coupling``.
        eight_inputs (bool): Target boundary of the heliospheric model.
            True: all eight variables (vr, vp, vt, n, T, Br, Bp, Bt) are imposed
            (EUHFORIA ``use_eight_inputs = True``), so the tangential components
            must be consistent with ideal MHD: the v' // B check can FAIL.
            False: only vr, n, T, Br are used (vt = vp = Bt = 0, Bp from Parker),
            so the induction and alignment checks are only informative (INFO).

    Returns:
        List[Tuple[str, str, str, str]]: (status, check name, details, advice),
        status in PASS / INFO / WARN / FAIL. ``advice`` explains a WARN / FAIL.
    """
    th = thresholds
    clt = maps["clt"]
    vr_kms = maps["vr"] / 1e3
    checks = []

    def add(ok: bool, name: str, details: str, advice: str, fail: bool = True,
            info: bool = False) -> None:
        if info:
            status = "INFO"
        elif ok:
            status = "PASS"
        else:
            status = "FAIL" if fail else "WARN"
        checks.append((status, name, details, advice))

    causal = ("information can travel back into the corona: the heliospheric boundary "
              "is ill-posed (move r_coupling outward or check the solution)")
    typical = "outside typical solar wind values (check the calibration of the COCONUT run)"

    # --- Hard requirements ---------------------------------------------------
    add(r_max_mesh >= 1.05 * r_coupling, "Coupling sphere inside the mesh",
        f"r_c = {r_coupling:g} Rsun, mesh outer radius = {r_max_mesh:.2f} Rsun",
        "lower r_coupling or extend the mesh")

    finite = all(np.all(np.isfinite(maps[k])) for k in ("vr", "rho", "pressure", "br"))
    positive = bool(np.all(maps["rho"] > 0) and np.all(maps["pressure"] > 0))
    add(finite and positive, "Finite values, rho > 0 and P > 0",
        f"min rho = {maps['rho'].min():.3e} kg/m^3, min P = {maps['pressure'].min():.3e} Pa",
        "unphysical states: the solution is corrupted or not converged")

    f_in = _area_fraction(vr_kms <= 0, clt)
    add(f_in == 0.0, "Outgoing flow (Vr > 0)",
        f"min Vr = {vr_kms.min():.1f} km/s, area with Vr <= 0: {100 * f_in:.2f} %",
        "inflow at the boundary cannot be imposed by the heliospheric model")

    for key, label in (("ms", "Super-sonic (Vr > c_s)"),
                       ("ma", "Super-Alfvenic (Vr > v_A)"),
                       ("mf", "Super-fast (Vr > c_f)")):
        f_sub = _area_fraction(maps[key] <= 1.0, clt)
        add(f_sub == 0.0, label,
            f"min M = {maps[key].min():.2f}, median M = {_weighted_median(maps[key], clt):.2f}, "
            f"area with M <= 1: {100 * f_sub:.2f} %", causal)

    for r_map, label in ((r_alfven, "Alfven"), (r_fast, "Fast")):
        r_top = np.nanmax(r_map) if np.any(np.isfinite(r_map)) else np.nan
        ok = bool(np.isfinite(r_top) and r_top < r_coupling)
        add(ok, f"{label} surface below the coupling sphere",
            f"max R_{label[0]} = {r_top:.2f} Rsun, median = {np.nanmedian(r_map):.2f} Rsun", causal)

    # --- Soft checks (typical solar wind values) -----------------------------
    r_top = np.nanmax(r_alfven) if np.any(np.isfinite(r_alfven)) else np.nan
    margin = th["alfven_margin"] * r_coupling
    add(bool(r_top <= margin), "Margin between Alfven surface and r_c",
        f"max R_A = {r_top:.2f} Rsun (warn above {margin:.2f} Rsun)",
        "the Alfven surface is close to the boundary: small changes may make it sub-Alfvenic",
        fail=False)

    lo, hi = th["vr_range_kms"]
    f_out = _area_fraction((vr_kms < lo) | (vr_kms > hi), clt)
    add(f_out == 0.0, f"Vr within [{lo:g}, {hi:g}] km/s",
        f"Vr in [{vr_kms.min():.0f}, {vr_kms.max():.0f}] km/s, area outside: {100 * f_out:.2f} %",
        typical, fail=False)

    t_mk = maps["t_euhforia"] / 1e6
    lo, hi = th["t_range_mk"]
    add(bool(t_mk.min() >= lo and t_mk.max() <= hi), f"T within [{lo:g}, {hi:g}] MK",
        f"T in [{t_mk.min():.2f}, {t_mk.max():.2f}] MK (EUHFORIA convention)", typical, fail=False)

    scale = (r_coupling / R_1AU_RSUN)**2
    n1au = _weighted_median(maps["rho"] / units.PROTON_MASS * 1e-6 * scale, clt)
    lo, hi = th["n_1au_range_cm3"]
    add(lo <= n1au <= hi, "Density scaled to 1 AU",
        f"median rho/mp x (r/1AU)^2 = {n1au:.2f} cm^-3 (typical [{lo:g}, {hi:g}])",
        typical + "; the density at 1 AU will be off by the same factor", fail=False)

    b1au = _weighted_median(np.abs(maps["br"]) * 1e9 * scale, clt)
    lo, hi = th["b_1au_range_nt"]
    add(lo <= b1au <= hi, "Open flux: |Br| scaled to 1 AU",
        f"median |Br| x (r/1AU)^2 = {b1au:.2f} nT (typical [{lo:g}, {hi:g}])",
        "open flux " + typical, fail=False)

    ratio = np.hypot(maps["vclt"], maps["vlon"]) / np.maximum(np.abs(maps["vr"]), 1e-30)
    f_nr = _area_fraction(ratio > th["nonradial_max"], clt)
    add(f_nr <= th["nonradial_area_max"], "Mostly radial flow",
        f"area with |V_tan|/Vr > {th['nonradial_max']:g}: {100 * f_nr:.2f} %",
        "strong tangential flow at the boundary", fail=False, info=not eight_inputs)

    # --- Tangential components (only imposed in the 8-input mode) ------------
    tangential = ("tangential components (Bt, Bp, vt, vp) not consistent with ideal MHD: "
                  "use the 4-input mode or improve the COCONUT solution beyond the Alfven surface "
                  "(convergence, radial resolution, outer boundary)")

    # Steady boundary: tangential E = -v x B must be curl-free (dBr/dt = 0)
    eps = induction["eps"]
    cap = np.radians(th["induction_polar_cap_deg"])
    rows = (clt > cap) & (clt < np.pi - cap)
    eps_in, clt_in = eps[rows], clt[rows]
    f_eps = _area_fraction(eps_in > th["induction_eps"], clt_in)
    add(f_eps <= th["induction_area_max"], "Steady Br: curl(-v x B)_r ~ 0",
        f"eps = |dBr/dt| r/(Vr|B|): median {_weighted_median(eps_in, clt_in):.3g}, "
        f"max {eps_in.max():.3g}, area with eps > {th['induction_eps']:g}: {100 * f_eps:.2f} %",
        "the solution is not steady at r_c (check convergence); " + tangential,
        fail=False, info=not eight_inputs)

    # Flow aligned with the field: v' x B ~ 0
    sin_vb = _weighted_median(alignment["sin_vb"], clt)
    sin_rb = _weighted_median(alignment["sin_rb"], clt)
    ratio_vb = sin_vb / max(sin_rb, 1e-30)
    details = (f"median angle(v',B) = {np.degrees(np.arcsin(min(sin_vb, 1.0))):.2f} deg, "
               f"angle(r,B) = {np.degrees(np.arcsin(min(sin_rb, 1.0))):.2f} deg, "
               f"ratio {ratio_vb:.2f} (warn above {th['alignment_ratio_max']:g}, "
               f"fail above {th['alignment_ratio_fail']:g}); "
               f"corr(v'_t, B_t): clt {alignment['corr_clt']:.2f}, lon {alignment['corr_lon']:.2f}")
    if eight_inputs and ratio_vb > th["alignment_ratio_fail"]:
        add(False, "Flow along the field (v' // B)", details, tangential, fail=True)
    else:
        add(ratio_vb <= th["alignment_ratio_max"], "Flow along the field (v' // B)", details,
            tangential, fail=False, info=not eight_inputs)

    return checks


def _plot_map(ax, data: np.ndarray, lon_deg: np.ndarray, clt_deg: np.ndarray, cmap, label: str,
              vmin=None, vmax=None, contour: np.ndarray | None = None, level: float = 1.0,
              contour_color: str = "k", norm=None) -> None:
    """Plot a (clt, lon) map with an optional contour line.

    ``lon_deg`` and ``clt_deg`` can be cell centres (same size as ``data``)
    or cell edges (one more point); contours need centres.
    """
    if norm is not None:
        im = ax.pcolormesh(lon_deg, clt_deg, data, cmap=cmap, norm=norm, shading="auto")
    else:
        im = ax.pcolormesh(lon_deg, clt_deg, data, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
    if contour is not None and np.nanmin(contour) < level < np.nanmax(contour):
        ax.contour(lon_deg, clt_deg, contour, levels=[level], colors=contour_color, linewidths=1.2)
    ax.set_xlim(0, 360)
    ax.set_ylim(180, 0)
    ax.set_xticks(np.arange(0, 361, 90))
    ax.set_yticks(np.arange(0, 181, 45))
    ax.set_xlabel("Longitude [deg]")
    ax.set_ylabel("Colatitude [deg]")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(label)


def _figure_maps(maps: Dict[str, np.ndarray], r_coupling: float, output_png: str, show: bool) -> None:
    """Figure 1: maps of the boundary quantities on the coupling sphere."""
    lon_deg = np.degrees(maps["lon"])
    clt_deg = np.degrees(maps["clt"])
    br_nt = maps["br"] * 1e9
    bmax = np.nanmax(np.abs(br_nt))
    # Log scale always including M = 1; negative Mach (Vr < 0) clipped to the lower bound
    def mach_scale(m: np.ndarray) -> Tuple[np.ndarray, LogNorm]:
        lo = max(min(0.5, float(np.nanmin(m))), 1e-2)
        hi = max(2.0, float(np.nanpercentile(m, 99.5)))
        return np.clip(m, lo, None), LogNorm(vmin=lo, vmax=hi)

    ma_plot, ma_norm = mach_scale(maps["ma"])
    mf_plot, mf_norm = mach_scale(maps["mf"])

    fig, axs = plt.subplots(2, 3, figsize=(17, 7.5))
    _plot_map(axs[0, 0], maps["vr"] / 1e3, lon_deg, clt_deg, "plasma", r"$V_r$ [km/s]",
              contour=br_nt, level=0.0, contour_color="w")
    _plot_map(axs[0, 1], maps["n_euhforia"] * 1e-6, lon_deg, clt_deg, cm.cm.thermal,
              r"$n$ [cm$^{-3}$]", contour=br_nt, level=0.0, contour_color="w")
    _plot_map(axs[0, 2], maps["t_euhforia"] / 1e6, lon_deg, clt_deg, cm.cm.haline,
              r"$T$ [MK]", contour=br_nt, level=0.0, contour_color="w")
    _plot_map(axs[1, 0], br_nt, lon_deg, clt_deg, cm.cm.balance, r"$B_r$ [nT]",
              vmin=-bmax, vmax=bmax, contour=br_nt, level=0.0)
    _plot_map(axs[1, 1], ma_plot, lon_deg, clt_deg, "viridis", r"$M_A = V_r / v_A$",
              norm=ma_norm, contour=maps["ma"], level=1.0, contour_color="r")
    _plot_map(axs[1, 2], mf_plot, lon_deg, clt_deg, "viridis", r"$M_f = V_r / c_f$",
              norm=mf_norm, contour=maps["mf"], level=1.0, contour_color="r")

    fig.suptitle(
        f"Coupling sphere r = {r_coupling:g} R$_\\odot$ (CFmesh frame, EUHFORIA n and T) - "
        "white: HCS ($B_r$ = 0), red: M = 1"
    )
    fig.tight_layout()
    fig.savefig(output_png, dpi=200)
    logger.info("Saved figure to %s", output_png)
    if show:
        plt.show()
    plt.close(fig)


def _figure_critical_surfaces(r_sonic: np.ndarray, r_alfven: np.ndarray, r_fast: np.ndarray,
                              r_coupling: float, output_png: str, show: bool) -> None:
    """Figure 2: Alfven surface radius map and histograms of the critical radii."""
    nb_th, nb_phi = r_alfven.shape
    # Bin edges (equal-area bins in cos(clt), see _critical_surface_radius)
    lon_edges = np.linspace(0.0, 360.0, nb_phi + 1)
    clt_edges = np.degrees(np.arccos(1.0 - 2.0 * np.linspace(0.0, 1.0, nb_th + 1)))

    fig, axs = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.4, 1]})
    _plot_map(axs[0], r_alfven, lon_edges, clt_edges, "magma", r"$R_A$ [R$_\odot$]",
              vmin=float(np.nanmin(r_alfven)), vmax=float(np.nanmax(r_alfven)))
    axs[0].set_title(f"Alfven surface radius (outermost $M_A \\leq 1$), r$_c$ = {r_coupling:g} R$_\\odot$")

    finite = [r[np.isfinite(r)] for r in (r_sonic, r_alfven, r_fast)]
    rmax = max(r_coupling * 1.1, max(float(f.max()) for f in finite if f.size))
    bins = np.linspace(1.0, rmax, 60)
    for f, label, color in zip(finite, ("Sonic", "Alfven", "Fast"), ("C0", "C1", "C2")):
        if f.size:
            axs[1].hist(f, bins=bins, histtype="step", linewidth=1.8, color=color,
                        label=f"{label} (max {f.max():.1f})")
    axs[1].axvline(r_coupling, color="r", linestyle="--", label=f"r$_c$ = {r_coupling:g}")
    axs[1].set_xlabel(r"Critical surface radius [R$_\odot$]")
    axs[1].set_ylabel("Number of angular bins")
    axs[1].legend()
    axs[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_png, dpi=200)
    logger.info("Saved figure to %s", output_png)
    if show:
        plt.show()
    plt.close(fig)


def _figure_radial_profiles(data: Dict[str, np.ndarray], mach: Dict[str, np.ndarray],
                            r_coupling: float, output_png: str, show: bool, nb_bins: int = 80) -> None:
    """Figure 3: Vr, M_A and M_f versus radius over all cells (median, 5-95 %, min-max)."""
    r = data["r"]
    edges = np.geomspace(r.min(), r.max(), nb_bins + 1)
    centers = np.sqrt(edges[1:] * edges[:-1])
    idx = np.clip(np.digitize(r, edges) - 1, 0, nb_bins - 1)

    quantities = [
        (data["vr"] / 1e3, r"$V_r$ [km/s]", None),
        (mach["ma"], r"$M_A = V_r / v_A$", 1.0),
        (mach["mf"], r"$M_f = V_r / c_f$", 1.0),
    ]

    fig, axs = plt.subplots(1, 3, figsize=(17, 4.5))
    for ax, (q, label, hline) in zip(axs, quantities):
        stats = np.full((nb_bins, 5), np.nan)
        for b in range(nb_bins):
            qb = q[idx == b]
            if qb.size:
                stats[b] = np.percentile(qb, [0, 5, 50, 95, 100])
        # Drop empty bins (the mesh has discrete radial layers)
        valid = np.isfinite(stats[:, 2])
        rc, st = centers[valid], stats[valid]
        ax.fill_between(rc, st[:, 0], st[:, 4], color="C0", alpha=0.15, label="min - max")
        ax.fill_between(rc, st[:, 1], st[:, 3], color="C0", alpha=0.35, label="5 - 95 %")
        ax.plot(rc, st[:, 2], color="C0", linewidth=1.8, label="median")
        ax.axvline(r_coupling, color="r", linestyle="--", label=f"r$_c$ = {r_coupling:g}")
        if hline is not None:
            ax.axhline(hline, color="k", linewidth=1.0)
            ax.set_yscale("symlog", linthresh=0.1)
        ax.set_xscale("log")
        ax.set_xlabel(r"Radius [R$_\odot$]")
        ax.set_ylabel(label)
        ax.grid(True, which="both", alpha=0.3)
    axs[0].legend(loc="lower right")

    fig.suptitle("Radial profiles over all cells")
    fig.tight_layout()
    fig.savefig(output_png, dpi=200)
    logger.info("Saved figure to %s", output_png)
    if show:
        plt.show()
    plt.close(fig)


def _figure_induction(maps: Dict[str, np.ndarray], induction: Dict[str, np.ndarray],
                      alignment: Dict[str, object], r_coupling: float, eps_level: float,
                      polar_cap_deg: float, output_png: str, show: bool) -> None:
    """Figure 4: boundary electric field E = -v x B, its radial curl and the v' / B alignment.

    dBr/dt and eps are masked in the polar caps (1/sin(clt) singularity).
    """
    lon_deg = np.degrees(maps["lon"])
    clt_deg = np.degrees(maps["clt"])
    br_nt = maps["br"] * 1e9
    e_max = float(np.nanmax(np.abs(np.r_[induction["e_clt"], induction["e_lon"]]))) * 1e3
    polar = (clt_deg < polar_cap_deg) | (clt_deg > 180.0 - polar_cap_deg)
    dbr = induction["dbr_dt"] * 1e9 * 3600.0  # nT/h
    dbr[polar, :] = np.nan
    d_max = float(np.nanpercentile(np.abs(dbr), 99))
    eps = np.clip(induction["eps"], 1e-5, None)
    eps[polar, :] = np.nan

    fig, axs = plt.subplots(2, 3, figsize=(19, 7.5))
    _plot_map(axs[0, 0], induction["e_clt"] * 1e3, lon_deg, clt_deg, cm.cm.balance,
              r"$E_\theta = -(\mathbf{v}\times\mathbf{B})_\theta$ [mV/m]",
              vmin=-e_max, vmax=e_max, contour=br_nt, level=0.0)
    _plot_map(axs[0, 1], induction["e_lon"] * 1e3, lon_deg, clt_deg, cm.cm.balance,
              r"$E_\phi = -(\mathbf{v}\times\mathbf{B})_\phi$ [mV/m]",
              vmin=-e_max, vmax=e_max, contour=br_nt, level=0.0)
    _plot_map(axs[1, 0], dbr, lon_deg, clt_deg, cm.cm.balance,
              r"$\partial B_r/\partial t = -(\nabla\times\mathbf{E})_r$ [nT/h]",
              vmin=-d_max, vmax=d_max, contour=br_nt, level=0.0)
    _plot_map(axs[1, 1], eps, lon_deg, clt_deg, "viridis",
              r"$\epsilon = |\partial_t B_r|\, r / (V_r |B|)$",
              norm=LogNorm(vmin=1e-4, vmax=max(1.0, float(np.nanmax(eps)))),
              contour=eps, level=eps_level, contour_color="r")

    # Misalignment of v' and B, in degrees
    ang = np.degrees(np.arcsin(np.clip(alignment["sin_vb"], 1e-4, 1.0)))
    _plot_map(axs[0, 2], ang, lon_deg, clt_deg, "magma", r"angle($\mathbf{v}'$, $\mathbf{B}$) [deg]",
              norm=LogNorm(vmin=0.1, vmax=max(10.0, float(np.nanpercentile(ang, 99)))),
              contour=br_nt, level=0.0, contour_color="c")

    # Tangential directions of v' and sign(Br) B: on the diagonal if v' // B
    ax = axs[1, 2]
    w = np.sin(maps["clt"])[:, None] * np.ones_like(ang)
    step = max(1, ang.size // 4000)
    idx = np.argsort(np.random.default_rng(0).random(ang.size))[::step]
    for key, color, name in (("clt", "C0", r"$\theta$"), ("lon", "C1", r"$\phi$")):
        x = alignment[f"bh_{key}"].ravel()[idx]
        y = alignment[f"vh_{key}"].ravel()[idx]
        ax.scatter(x, y, s=3 * w.ravel()[idx], color=color, alpha=0.4,
                   label=f"{name}: corr = {alignment[f'corr_{key}']:.2f}")
    lim = float(np.nanpercentile(np.abs(np.r_[alignment["bh_clt"].ravel(), alignment["bh_lon"].ravel()]), 99.5))
    ax.plot([-lim, lim], [-lim, lim], color="k", linewidth=1)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r"sign($B_r$) $B_t / |B|$")
    ax.set_ylabel(r"$v'_t / |v'|$")
    ax.set_title("Tangential directions (diagonal: v' // B)")
    ax.legend(loc="upper left", markerscale=3)
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"Boundary electric field at r = {r_coupling:g} R$_\\odot$ (CFmesh frame) - "
        f"black: HCS, red: $\\epsilon$ = {eps_level:g}, poles < {polar_cap_deg:g} deg masked"
    )
    fig.tight_layout()
    fig.savefig(output_png, dpi=200)
    logger.info("Saved figure to %s", output_png)
    if show:
        plt.show()
    plt.close(fig)


def _radial_scan(
    data: Dict[str, np.ndarray],
    r_coupling: float,
    gamma: float,
    omega_frame: float = 0.0,
    nb_r: int = 40,
    nb_th: int = 45,
    nb_phi: int = 90,
    eps: float = 0.01,
    lat_max_deg: float = 60.0,
) -> Dict[str, np.ndarray]:
    """Follow the boundary electric field and the field / flow geometry with radius.

    On spheres from the inner boundary to the outer boundary:
    - area-weighted correlation of r E'_clt and r E'_lon with their values on the
      coupling sphere: shows from which height the boundary E field is set,
    - median of |B_clt / B_r| and |V_clt / V_r| for |lat| < ``lat_max_deg``:
      in a steady ideal solution v' is parallel to B, so both ratios should
      follow each other; a split points to non-ideal (numerical) effects.

    Args:
        data (Dict[str, np.ndarray]): Cell data (with rho).
        r_coupling (float): Coupling radius [Rsun].
        gamma (float): Adiabatic index.
        omega_frame (float): Rotation rate of the frame for E' [rad/s].
        nb_r (int): Number of spheres.
        nb_th (int): Number of colatitude points per sphere.
        nb_phi (int): Number of longitude points per sphere.
        eps (float): Offset from the poles [rad].
        lat_max_deg (float): Latitude limit for the medians [deg].

    Returns:
        Dict[str, np.ndarray]: r, corr_e_clt, corr_e_lon, bt_br, vt_vr, sin_vb
        (misalignment of v' and B) and sin_rb (angle of B to the radial), 1D arrays.
    """
    r_lo = float(data["r"].min()) * 1.01
    r_hi = float(data["r"].max()) * 0.97
    radii = np.unique(np.r_[np.geomspace(r_lo, r_hi, nb_r), r_coupling])
    radii = radii[(radii >= r_lo) & (radii <= r_hi)]

    ref = _interpolate_on_sphere(data, r_coupling, nb_th, nb_phi, eps, gamma)
    ref_e = _electric_field(ref, r_coupling, omega_frame)
    clt = ref["clt"]
    w = np.broadcast_to(np.sin(clt)[:, None], ref["vr"].shape)
    band = np.abs(90.0 - np.degrees(clt)) < lat_max_deg

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        a = a - np.average(a, weights=w)
        b = b - np.average(b, weights=w)
        return float(np.average(a * b, weights=w)
                     / np.sqrt(np.average(a**2, weights=w) * np.average(b**2, weights=w)))

    out = {k: np.full(radii.size, np.nan)
           for k in ("corr_e_clt", "corr_e_lon", "bt_br", "vt_vr", "sin_vb", "sin_rb")}
    for i, r in enumerate(radii):
        m = _interpolate_on_sphere(data, r, nb_th, nb_phi, eps, gamma)
        e_clt, e_lon = _electric_field(m, r, omega_frame)
        out["corr_e_clt"][i] = corr(r * e_clt, r_coupling * ref_e[0])
        out["corr_e_lon"][i] = corr(r * e_lon, r_coupling * ref_e[1])
        bt_br = np.abs(m["bclt"] / np.where(m["br"] == 0, 1e-30, m["br"]))
        vt_vr = np.abs(m["vclt"] / np.where(m["vr"] == 0, 1e-30, m["vr"]))
        out["bt_br"][i] = _weighted_median(bt_br[band], clt[band])
        out["vt_vr"][i] = _weighted_median(vt_vr[band], clt[band])
        al = _alignment(m, r, omega_frame)
        out["sin_vb"][i] = _weighted_median(al["sin_vb"][band], clt[band])
        out["sin_rb"][i] = _weighted_median(al["sin_rb"][band], clt[band])
    out["r"] = radii
    return out


def _figure_boundary_origin(scan: Dict[str, np.ndarray], r_coupling: float, r_alfven_max: float,
                            lat_max_deg: float, output_png: str, show: bool) -> None:
    """Figure 5: where the boundary E field comes from, and field / flow alignment."""
    r = scan["r"]
    ticks = [t for t in (1, 2, 3, 5, 10, r_coupling) if 0.98 * r.min() <= t <= r.max() * 1.01]

    fig, axs = plt.subplots(1, 2, figsize=(15, 5))
    ax = axs[0]
    ax.axvspan(r.min(), r_alfven_max, color="0.5", alpha=0.12,
               label=f"sub-Alfvenic ($r <$ max $R_A$ = {r_alfven_max:.1f})")
    ax.plot(r, scan["corr_e_clt"], color="C0", linewidth=2, label=r"$r E'_\theta$")
    ax.plot(r, scan["corr_e_lon"], color="C1", linewidth=2, label=r"$r E'_\phi$")
    ax.set_ylabel(f"correlation with the {r_coupling:g} R$_\\odot$ value")
    ax.set_ylim(-0.1, 1.05)
    ax.legend(loc="lower right")

    ax = axs[1]
    ax.plot(r, scan["bt_br"], color="C0", linewidth=2, label=r"$|B_\theta / B_r|$")
    ax.plot(r, scan["vt_vr"], color="C1", linewidth=2, label=r"$|v_\theta / v_r|$")
    ax.plot(r, scan["sin_vb"], color="k", linewidth=2, label=r"$\sin(\mathbf{v}', \mathbf{B})$")
    ax.plot(r, scan["sin_rb"], color="0.5", linewidth=1.5, linestyle="--",
            label=r"$\sin(\hat{r}, \mathbf{B})$")
    ax.set_yscale("log")
    ax.set_ylabel(f"median, |lat| < {lat_max_deg:g}$^\\circ$")
    ax.legend(loc="upper right")

    for ax in axs:
        ax.axvline(r_coupling, color="r", linestyle="--", linewidth=1)
        ax.set_xscale("log")
        ax.set_xlim(min(ticks[0], r.min()), r.max())
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.set_xlabel(r"r [R$_\odot$]")
        ax.grid(True, which="major", alpha=0.3)

    fig.suptitle("Origin of the boundary electric field and alignment of v and B")
    fig.tight_layout()
    fig.savefig(output_png, dpi=200)
    logger.info("Saved figure to %s", output_png)
    if show:
        plt.show()
    plt.close(fig)


def diagnose_coupling(
    input_cfmesh: str,
    output_dir: str,
    r_coupling: float = 21.5,
    nb_th: int = 90,
    nb_phi: int = 180,
    eps: float = 0.01,
    gamma: float = 5.0 / 3.0,
    thresholds: Dict[str, object] | None = None,
    omega_frame: float = 0.0,
    eight_inputs: bool = True,
    radial_scan: bool = True,
    show: bool = False,
) -> Dict[str, object]:
    """Check whether a COCONUT solution can drive a heliospheric model.

    Writes ``coupling_report.txt`` and the figures in ``output_dir``
    (see the module docstring).

    Args:
        input_cfmesh (str): Path to the CFmesh file.
        output_dir (str): Directory for the report and the figures (created if needed).
        r_coupling (float): Radius of the coupling sphere [Rsun]. 21.5 = 0.1 AU.
        nb_th (int): Number of colatitude points of the maps.
        nb_phi (int): Number of longitude points of the maps.
        eps (float): Offset from the poles [rad].
        gamma (float): Adiabatic index used for the sound speed.
        thresholds (Dict[str, object] | None): Overrides of ``DEFAULT_THRESHOLDS``.
        omega_frame (float): Rotation rate [rad/s] of the frame used for E' = -(v - Omega x r) x B
            (induction check and radial scan). 0 = CFmesh frame.
        eight_inputs (bool): Boundary used by the heliospheric model. True: all eight
            variables of the .dat are imposed (EUHFORIA ``use_eight_inputs = True``), the
            tangential components must then be consistent (v' // B check can FAIL).
            False: only vr, n, T, Br are used, the tangential checks are INFO only.
        radial_scan (bool): If True, compute the radial scan (figure 5, ~1 min).
        show (bool): If True, show the figures interactively.

    Returns:
        Dict[str, object]: ``status`` (PASS / WARN / FAIL), ``checks`` (list of
        (status, name, details, advice)), ``maps`` (coupling sphere maps),
        ``induction``, ``alignment`` and ``scan`` (radial scan or None).
    """
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Reading %s", input_cfmesh)
    data = _read_cfmesh_quantities(input_cfmesh)
    data["rho"] = data["density"] * units.PROTON_MASS  # kg/m^3
    mach = _mach_numbers(data, gamma)
    r_max_mesh = float(data["r"].max())
    logger.info("%d cells, r in [%.3f, %.3f] Rsun", data["r"].size, data["r"].min(), r_max_mesh)

    logger.info("Interpolating on the coupling sphere r = %g Rsun", r_coupling)
    maps = _interpolate_on_sphere(data, r_coupling, nb_th, nb_phi, eps, gamma)

    # Critical surfaces on a coarser angular grid (one value per bin needs cells in each bin)
    nb_th_c, nb_phi_c = max(nb_th // 2, 10), max(nb_phi // 2, 20)
    r_sonic = _critical_surface_radius(data, mach["ms"], nb_th_c, nb_phi_c, r_coupling)
    r_alfven = _critical_surface_radius(data, mach["ma"], nb_th_c, nb_phi_c, r_coupling)
    r_fast = _critical_surface_radius(data, mach["mf"], nb_th_c, nb_phi_c, r_coupling)

    induction = _induction_consistency(maps, r_coupling, omega_frame)
    alignment = _alignment(maps, r_coupling, omega_frame)
    checks = _run_checks(maps, r_alfven, r_fast, r_coupling, r_max_mesh, th, induction, alignment,
                         eight_inputs)
    statuses = [c[0] for c in checks]
    status = "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else "PASS")  # INFO ignored

    mode = ("8-input boundary (vr, vp, vt, n, T, Br, Bp, Bt imposed)" if eight_inputs
            else "4-input boundary (vr, n, T, Br; vt = vp = Bt = 0, Bp from Parker)")
    lines = [
        "COCONUT -> heliosphere coupling diagnostic",
        f"CFmesh        : {input_cfmesh}",
        f"Target        : {mode}",
        f"Coupling r    : {r_coupling:g} Rsun ({maps['n_cells']} cells in the +-5 % shell)",
        f"Mesh radius   : [{data['r'].min():.3f}, {r_max_mesh:.3f}] Rsun",
        "",
    ]
    lines += [f"[{s:4s}] {name:42s} {details}" for s, name, details, _ in checks]
    lines += ["", f"VERDICT: {status}"]
    target = "8-input" if eight_inputs else "4-input"
    if status == "FAIL":
        lines.append(f"The solution should NOT be used as {target} heliospheric input at this radius:")
    elif status == "WARN":
        lines.append(f"The solution can be used as {target} heliospheric input, with these caveats:")
    else:
        lines.append(f"The solution can be used as {target} heliospheric input at this radius.")
    for s_, name, _, advice in checks:
        if s_ in ("FAIL", "WARN"):
            lines.append(f"  - [{s_}] {name}: {advice}")

    report_path = os.path.join(output_dir, "coupling_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    log = {"PASS": logger.info, "INFO": logger.info, "WARN": logger.warning, "FAIL": logger.error}
    for s_, name, details, _ in checks:
        log[s_]("[%s] %s: %s", s_, name, details)
    log[status]("VERDICT: %s (report: %s)", status, report_path)
    for line in lines[lines.index(f"VERDICT: {status}") + 1:]:
        log[status](line)

    _figure_maps(maps, r_coupling, os.path.join(output_dir, "coupling_maps.png"), show)
    _figure_critical_surfaces(r_sonic, r_alfven, r_fast, r_coupling,
                              os.path.join(output_dir, "critical_surfaces.png"), show)
    _figure_radial_profiles(data, mach, r_coupling,
                            os.path.join(output_dir, "radial_profiles.png"), show)
    _figure_induction(maps, induction, alignment, r_coupling, th["induction_eps"], th["induction_polar_cap_deg"],
                      os.path.join(output_dir, "induction_check.png"), show)

    scan = None
    if radial_scan:
        logger.info("Radial scan of E' and of the field / flow geometry")
        scan = _radial_scan(data, r_coupling, gamma, omega_frame)
        _figure_boundary_origin(scan, r_coupling, float(np.nanmax(r_alfven)), 60.0,
                                os.path.join(output_dir, "boundary_origin.png"), show)

    return {"status": status, "checks": checks, "maps": maps, "induction": induction,
            "alignment": alignment, "scan": scan}


if __name__ == "__main__":
    # --- User inputs (edit these) ---
    input_cfmesh = "E:/euhforia/2017/result_fullmhd/corona.CFmesh"
    output_dir = "E:/euhforia/2017/result_fullmhd/coupling_diagnostic"

    # Coupling sphere (21.5 Rsun = 0.1 AU, EUHFORIA default)
    r_coupling = 21.5

    # Resolution of the maps on the coupling sphere
    nb_th = 90
    nb_phi = 180

    # Boundary of the heliospheric model: True = EUHFORIA use_eight_inputs (vr, vp, vt, n, T,
    # Br, Bp, Bt imposed), False = 4 inputs (vr, n, T, Br; tangential components not used)
    eight_inputs = True

    # Optional: change the typical solar wind ranges (WARN only)
    thresholds = {
        # "vr_range_kms": (250.0, 900.0),
    }

    diagnose_coupling(
        input_cfmesh=input_cfmesh,
        output_dir=output_dir,
        r_coupling=r_coupling,
        nb_th=nb_th,
        nb_phi=nb_phi,
        thresholds=thresholds,
        eight_inputs=eight_inputs,
        show=False,
    )
