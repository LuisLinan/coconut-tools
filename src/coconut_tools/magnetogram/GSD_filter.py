"""
Preprocess magnetograms with grid-scaled surface diffusion (GSD).

This module plugs the processing of ``grid_scaled_surface_diffusion`` into the
shared magnetogram pipeline (acquisition, reading, Carrington or Stonyhurst
longitude, output names, time series). The physics is the one of that script:

1. flux-preserving remap to a uniform theta-phi grid of ``res_deg`` degrees;
2. surface diffusion dB_r/dt = div(nu grad B_r) to t = 1, with
   nu = factor (H^2 + H^2) and H = sqrt(4 pi / N) the mean spacing of the N
   inner-boundary nodes of the mesh (or ``nu_scale_deg``, or the
   latitude-dependent nu of the grid with ``grid_nu``);
3. multiplicative flux balance (its own: ``flux_correct`` is refused);
4. bilinear interpolation to the inner-boundary nodes of the CFmesh, which are
   the points of the ``.dat`` file.

Unlike the other filters, the ``.dat`` file holds the mesh nodes, not the
magnetogram grid, and is only valid for that mesh. Br is written as
``Br / 2.2 * amp``, as for the other filters. The figures are the standard
original / processed figure (processed map on its own grid) and
``<figure>_mesh.png``, the mesh faces coloured by the node values.

Method: Caplan et al. 2021 (arXiv:2102.05618) and 2025 (arXiv:2501.06377),
see ``grid_scaled_surface_diffusion``.

Author: Rayan Dhib
Pipeline integration: Luis
"""
from functools import lru_cache
from typing import Any
import os

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from coconut_tools.magnetogram import grid_scaled_surface_diffusion as gsd
from coconut_tools.magnetogram.core.config import _as_bool
from coconut_tools.magnetogram.core.coordinates import theta_cell_edges
from coconut_tools.magnetogram.processing.pipeline import (
    OUTPUT_SCALE_DIVISOR,
    FilterStep,
    run_config,
    run_magnetogram_pipeline,
)
from coconut_tools.magnetogram.visualization.plotting import (
    _symmetric_color_limit,
    plot_maps,
)
from coconut_tools.tools.logger_config import setup_logger

logger = setup_logger(__name__)


# ---------------------------------------------------------------------------------------------- mesh
@lru_cache(maxsize=4)
def read_mesh_surface(mesh: str, trs: str = "Inlet") -> dict[str, Any]:
    """Read the inner-boundary surface of an ASCII CFmesh once per (mesh, trs).

    Returns a dictionary with the node coordinates ``xyz`` (unit sphere), the
    faces as local node indices ``faces``, the face areas ``face_areas``, the
    node areas ``node_areas`` and the mean node spacing ``H`` (rad).
    """
    logger.info("Reading the %s surface of %s", trs, mesh)
    ids, xyz, faces = gsd.read_cfmesh_surface(mesh, trs)
    face_areas, node_areas, loc = gsd.face_areas(ids, xyz, faces)
    radius = np.linalg.norm(xyz, axis=1)
    surface = {
        "xyz": xyz,
        "faces": loc,
        "face_areas": face_areas,
        "node_areas": node_areas,
        "H": float(np.sqrt(4.0 * np.pi / ids.size)),
        "radius_error": float(np.abs(radius - 1.0).max()),
    }
    logger.info(
        "Mesh %s, TRS %s: %d faces, %d nodes, H = %.3f deg, sum of face areas / 4 pi %.5f",
        mesh, trs, len(loc), ids.size, np.degrees(surface["H"]), face_areas.sum() / (4.0 * np.pi),
    )
    if surface["radius_error"] > 1.0e-6:
        logger.warning(
            "Boundary nodes are up to %.2e away from r = 1 (GSD expects the unit sphere).",
            surface["radius_error"],
        )
    return surface


def node_values(Br_grid: np.ndarray, grid: dict[str, np.ndarray], surface: dict[str, Any]) -> np.ndarray:
    """Bilinear interpolation of a map on the GSD grid to the mesh nodes."""
    xyz = surface["xyz"]
    theta = np.arccos(np.clip(xyz[:, 2], -1.0, 1.0))
    phi = np.arctan2(xyz[:, 1], xyz[:, 0])
    return gsd.bilinear_to_points(Br_grid, grid["theta"], grid["phi"], theta, phi)


# ---------------------------------------------------------------------------------------------- settings
def resolve_gsd_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Read the GSD keys of a configuration.

    Keys: ``mesh`` (required, ASCII CFmesh), ``trs`` (default ``"Inlet"``),
    ``factor`` (default 0.5), ``res_deg`` (default 0.5), ``nu_scale_deg``
    (spacing H in degrees instead of the mesh value) or ``grid_nu`` (nu of
    the ``res_deg`` grid, needs an explicit ``res_deg``).
    """
    if _as_bool(config.get("flux_correct", False)):
        raise ValueError(
            "flux_correct is not available with GSD: the filter applies its own "
            "multiplicative flux balance. Set flux_correct to False."
        )
    mesh = config.get("mesh")
    if not mesh:
        raise ValueError("GSD needs 'mesh': the ASCII CFmesh whose inner boundary receives the .dat values.")
    mesh = os.path.abspath(os.fspath(mesh))
    if not os.path.isfile(mesh):
        raise FileNotFoundError(f"Mesh not found: {mesh}")
    factor = float(config.get("factor", 0.5))
    if factor <= 0.0:
        raise ValueError("factor must be positive.")
    grid_nu = _as_bool(config.get("grid_nu", False))
    nu_scale_deg = config.get("nu_scale_deg")
    if grid_nu and nu_scale_deg is not None:
        raise ValueError("grid_nu and nu_scale_deg exclude each other.")
    if grid_nu and config.get("res_deg") is None:
        raise ValueError("grid_nu needs res_deg: the res_deg grid then sets the smoothing.")
    res_deg = float(config.get("res_deg", 0.5))
    if res_deg <= 0.0:
        raise ValueError("res_deg must be positive.")
    if nu_scale_deg is not None and float(nu_scale_deg) <= 0.0:
        raise ValueError("nu_scale_deg must be positive.")
    return {
        "mesh": mesh,
        "trs": config.get("trs", "Inlet"),
        "factor": factor,
        "res_deg": res_deg,
        "nu_scale_deg": None if nu_scale_deg is None else float(nu_scale_deg),
        "grid_nu": grid_nu,
        "amp": float(config.get("amp", 1)),
    }


# ---------------------------------------------------------------------------------------------- filter
def _flux(Br, area):
    """Peak |Br| (G), unsigned and net flux (Mx) on cells of the given areas (unit sphere)."""
    unsigned = float(np.sum(np.abs(Br) * area) * gsd.RSUN_CM**2)
    net = float(np.sum(Br * area) * gsd.RSUN_CM**2)
    return {
        "peak_G": float(np.abs(Br).max()),
        "unsigned_flux_Mx": unsigned,
        "net_flux_Mx": net,
        "net_over_unsigned": net / unsigned if unsigned > 0.0 else 0.0,
    }


def _log_flux(name, flux):
    logger.info(
        "%s: peak |Br| %.2f G, unsigned flux %.4e Mx, net flux %.4e Mx (net/unsigned %.2e)",
        name, flux["peak_G"], flux["unsigned_flux_Mx"], flux["net_flux_Mx"], flux["net_over_unsigned"],
    )


def filter_radial_field_gsd(
    Br: np.ndarray,
    phi: np.ndarray,
    theta: np.ndarray,
    surface: dict[str, Any],
    factor: float = 0.5,
    res_deg: float = 0.5,
    nu_scale_deg: float | None = None,
    grid_nu: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Grid-scaled surface diffusion of Br (G).

    Args:
        Br: 2D radial field in G, rows north to south.
        phi: 1D longitude centres (radians); a seam (e.g. after the Stonyhurst
            rotation) is allowed.
        theta: 1D colatitude centres (radians), north to south.
        surface: Mesh surface from ``read_mesh_surface``.
        factor: Diffusivity factor.
        res_deg: Spacing of the processing grid in degrees.
        nu_scale_deg: Spacing H in degrees instead of the mesh value.
        grid_nu: Latitude-dependent nu of the ``res_deg`` grid.

    Returns:
        Processed Br (G) on the uniform ``res_deg`` grid, that grid (centres
        ``theta``, ``phi`` and edges ``theta_edges``, ``phi_edges``) and the
        diagnostics ``gsd_info``.
    """
    logger.info("Begin grid-scaled surface diffusion")
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    if phi.size > 1 and np.isclose(np.mod(phi[-1] - phi[0], 2.0 * np.pi), 0.0, atol=1.0e-9):
        # duplicate periodic column (WSO): counted once in the remap
        Br, phi = Br[:, :-1], phi[:-1]

    H_mesh = surface["H"]
    if grid_nu:
        nu_const = None
        H = None
        logger.info("nu = %g (dth^2 + (dph sin th)^2) of the %g deg grid (latitude-dependent)", factor, res_deg)
    else:
        H = np.radians(nu_scale_deg) if nu_scale_deg is not None else H_mesh
        nu_const = factor * 2.0 * H**2
        logger.info(
            "nu = %g (H^2 + H^2), H = %.3f deg (%s): nu = %.4e; Y_lm damped by exp(-nu l(l+1)), 1/e at l = %.1f",
            factor, np.degrees(H), "given" if nu_scale_deg is not None else "mesh", nu_const,
            0.5 * (np.sqrt(1.0 + 4.0 / nu_const) - 1.0),
        )
        if res_deg > 0.5 * np.degrees(H):
            logger.warning(
                "res_deg %g deg is larger than H/2 = %.3f deg; the diffusion is then less accurate",
                res_deg, 0.5 * np.degrees(H),
            )

    Bm, Brr, tc, pc, te, pe = gsd.process(Br, theta, phi, res_deg, factor, nu_const)
    grid = {"theta": tc, "phi": pc, "theta_edges": te, "phi_edges": pe}

    area_raw = np.abs(np.diff(np.cos(theta_cell_edges(theta))))[:, None] * (2.0 * np.pi / phi.size)
    area_grid = gsd.cell_areas(te, pe)
    br_nodes = node_values(Bm, grid, surface)
    br_faces = np.array([br_nodes[face].mean() for face in surface["faces"]])
    fluxes = {
        "raw": _flux(Br, area_raw),
        "remapped": _flux(Brr, area_grid),
        "processed": _flux(Bm, area_grid),
        "mesh_faces": _flux(br_faces, surface["face_areas"]),
    }
    for name, label in (("raw", "raw map"), ("remapped", "remapped"), ("processed", "processed"),
                        ("mesh_faces", "mesh faces (mean of the node values)")):
        _log_flux(label, fluxes[name])
    gsd_info = {
        "factor": factor,
        "res_deg": res_deg,
        "nu_mode": "grid" if grid_nu else ("given" if nu_scale_deg is not None else "mesh"),
        "H_mesh_deg": float(np.degrees(H_mesh)),
        "H_deg": None if H is None else float(np.degrees(H)),
        "nu": nu_const,
        "l_1_over_e": None if nu_const is None else float(0.5 * (np.sqrt(1.0 + 4.0 / nu_const) - 1.0)),
        "n_nodes": int(surface["xyz"].shape[0]),
        "n_faces": len(surface["faces"]),
        "fluxes": fluxes,
    }
    logger.info("End grid-scaled surface diffusion")
    return Bm, grid, gsd_info


def _apply_gsd(
    Br: np.ndarray,
    Theta: np.ndarray,
    Phi: np.ndarray,
    settings: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """GSD step of the shared pipeline: processed Br (G) on the GSD grid."""
    surface = read_mesh_surface(settings["mesh"], settings["trs"])
    filtered, grid, gsd_info = filter_radial_field_gsd(
        Br,
        Phi[0, :],
        Theta[:, 0],
        surface,
        factor=settings["factor"],
        res_deg=settings["res_deg"],
        nu_scale_deg=settings["nu_scale_deg"],
        grid_nu=settings["grid_nu"],
    )
    return filtered, {"gsd_info": gsd_info, "gsd_grid": grid}


def write_gsd_file(output_name, Br_final, Theta, Phi, r_st, settings, extra_metadata):
    """Write ``x y z Br`` at the mesh nodes (Br_final already ``/2.2 * amp``)."""
    if r_st != 1.0:
        logger.warning("r_st = %g is ignored by GSD: the node coordinates are copied from the mesh.", r_st)
    surface = read_mesh_surface(settings["mesh"], settings["trs"])
    values = node_values(Br_final, extra_metadata["gsd_grid"], surface)
    output_dir = os.path.dirname(output_name)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    logger.info("Writing BC file at the %d mesh nodes", values.size)
    gsd.write_dat(output_name, surface["xyz"], values)
    logger.info("End of writing BC file")


# ---------------------------------------------------------------------------------------------- figures
def mesh_figure_path(figure_path: str) -> str:
    root, ext = os.path.splitext(figure_path)
    return f"{root}_mesh{ext or '.png'}"


def plot_mesh_sphere(surface: dict[str, Any], br_nodes: np.ndarray, output_path: str, title: str | None = None):
    """Mesh faces coloured by the mean of their node values (G), from 4 longitudes and both poles."""
    tris = [surface["xyz"][face] for face in surface["faces"]]
    values = np.array([br_nodes[face].mean() for face in surface["faces"]])
    limit = _symmetric_color_limit(values)
    cmap = plt.get_cmap("RdBu_r")
    colors = cmap(np.clip(0.5 + 0.5 * values / limit, 0.0, 1.0))
    views = [(0, 0, "lon 0"), (0, 90, "lon 90"), (0, 180, "lon 180"), (0, 270, "lon 270"),
             (90, 0, "north pole"), (-90, 0, "south pole")]
    fig = plt.figure(figsize=(18, 3.8))
    for k, (elev, azim, name) in enumerate(views):
        ax = fig.add_subplot(1, len(views), k + 1, projection="3d")
        ax.add_collection3d(Poly3DCollection(tris, facecolors=colors, edgecolors="none"))
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
        ax.set_box_aspect((1, 1, 1), zoom=1.7)
        ax.set_proj_type("ortho")
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_title(name, fontsize=9)
    if title:
        fig.suptitle(title, fontsize=11)
    mappable = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-limit, limit))
    extend = "both" if np.abs(values).max() > limit else "neither"
    fig.colorbar(mappable, ax=fig.axes, label="Br [G]", shrink=0.8, extend=extend)
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fig.savefig(output_path, dpi=110)
    plt.close(fig)


def plot_gsd(Br, Br_final, Theta, Phi, map_type, visu_type, figure_path, figure_date, settings, extra_metadata):
    """Standard original / processed figure, plus ``<figure>_mesh.png``."""
    grid = extra_metadata["gsd_grid"]
    plot_maps(
        Br,
        Br_final,
        Theta[:, 0],
        Phi[0, :],
        map_type,
        visu_type,
        output_path=figure_path,
        date=figure_date,
        theta_mode=grid["theta"],
        phi_mode=grid["phi"],
    )
    surface = read_mesh_surface(settings["mesh"], settings["trs"])
    # node values in G: Br_final is Br / 2.2 * amp
    br_nodes = node_values(Br_final, grid, surface) * OUTPUT_SCALE_DIVISOR / settings["amp"]
    path = mesh_figure_path(figure_path)
    plot_mesh_sphere(
        surface, br_nodes, path,
        title=f"{map_type}, GSD on {os.path.basename(settings['mesh'])} ({settings['trs']}, {br_nodes.size} nodes)",
    )
    logger.info("Mesh figure: %s", path)


GSD_STEP = FilterStep(
    resolve_settings=resolve_gsd_settings,
    apply=_apply_gsd,
    configurable_flux_stage=False,
    log_final=None,
    write=write_gsd_file,
    plot=plot_gsd,
)
"""Grid-scaled surface-diffusion step for ``processing.pipeline.run_magnetogram_pipeline``."""


def process_magnetogram_date(
    config: dict[str, Any],
    target_date,
    method_used: str = "GSD",
    output_path_fig: str | None = None,
    unique_names: bool = False,
) -> dict[str, Any]:
    """Process one target time with the grid-scaled surface-diffusion pipeline.

    Runs the shared pipeline (``processing.pipeline.run_magnetogram_pipeline``):
    read or interpolate the magnetogram, effective time, optional Stonyhurst
    rotation, GSD (remap, diffusion, its own flux balance), ``/2.2 * amp``,
    boundary file at the mesh nodes and optional figures.

    Args:
        config (dict[str, Any]): Processing configuration: the common keys of
            ``run_magnetogram_pipeline`` (``flux_correct`` must stay False and
            ``r_st`` is ignored) plus ``mesh``, ``trs``, ``factor``,
            ``res_deg``, ``nu_scale_deg``, ``grid_nu``.
        target_date: Requested processing time.
        method_used (str): Method label used in output filenames.
        output_path_fig (str | None): Figure file or directory, resolved with
            ``resolve_figure_path`` at the effective time. The mesh figure is
            written next to it with the ``_mesh`` suffix.
        unique_names (bool): Append the effective time to the ``.dat`` and
            figure names; set by ``process_config`` for a time series.

    Returns:
        dict[str, Any]: Processing metadata, including target ``date``,
        ``effective_date``, output paths, selected local file, rotation angle,
        ``gsd_info`` (settings, H, nu, peaks and fluxes of each stage) and
        ``gsd_grid`` (centres and edges of the processing grid).
    """
    return run_magnetogram_pipeline(
        config,
        target_date,
        GSD_STEP,
        method_used=method_used,
        output_path_fig=output_path_fig,
        unique_names=unique_names,
    )


def process_config(config: dict[str, Any], method_used: str = "GSD") -> list[dict[str, Any]]:
    """Process all target times described by one GSD config.

    See ``processing.pipeline.run_config``: one target, or a time series with
    ``cadence_hours`` and ``total_hours`` whose outputs receive the effective
    magnetogram time. The mesh is read once for the whole series.

    Args:
        config (dict[str, Any]): Processing configuration.
        method_used (str): Method label used in output filenames.

    Returns:
        list[dict[str, Any]]: Per-date processing results.
    """
    return run_config(config, process_magnetogram_date, method_used)


if __name__ == "__main__":

    base_output_dir = r"C:\Users\luisl\Desktop\testmagnetogram\test"
    label = "gsd_factor05"
    output_dir = os.path.join(base_output_dir, label)
    figure_output_dir = os.path.join(base_output_dir, "images")

    configs = [{
        "date": "2019-07-02T12:00:00",
        "amp": 1,
        "write_map": True,
        "show_map": True,
        "visu_type": "sinlat",
        "carrington": False,
        "rotate_to_stonyhurst": True,
        "interpolation": False,
        "interpolation_order": 2,
        "resize": False, # not needed for GSD, which remaps to its own grid
        "flux_correct": False,           # GSD applies its own multiplicative flux balance
        "map_type": "hmi_polfil",
        "output_dir": output_dir,
        "download_dir": output_dir,
        "output_path_fig": os.path.join(figure_output_dir, f"{label}_gsd.png"),
        # GSD keys
        "mesh": r"C:\Users\luisl\Documents\Travail\COCONUT\Meshes\BCindependent6.CFmesh",
        "trs": "Inlet",                  # inner-boundary TRS of the mesh
        "factor": 0.5,                   # nu = factor (H^2 + H^2), H = mean node spacing of the mesh
        "res_deg": 0.5,                  # processing grid in degrees, at most H/2
        # "nu_scale_deg": 2.0,           # H in degrees instead of the mesh value
        # "grid_nu": True,               # nu of the res_deg grid (MAS-like), needs res_deg
        }]

    # for time evolving add : cadence_hours and total_hours to the config dictionary, e.g.:
    # "cadence_hours": 3,
    # "total_hours": 72,

    for config in configs:
        try:
            process_config(config, method_used="GSD")
        except Exception as exc:
            logger.warning(
                f'Failed to process {config["date"]} and {config["map_type"]}: {exc}'
            )
            continue
