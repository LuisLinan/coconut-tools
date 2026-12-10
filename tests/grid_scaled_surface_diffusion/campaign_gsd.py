#!/usr/bin/env python3
"""Test campaign of GSD_filter.py: map types, dates, Carrington vs Stonyhurst, AI maps.

Not a pytest test (network, mesh outside the repository). Three sets of runs through the shared pipeline
(``GSD_filter.process_config``), all on the inner boundary of BCindependent6.CFmesh:

- types:  HMI_polfil, HMI_small, HMI_hourly, GONG_mrzqs, GONG_mrbqs, ADAPT, HMI_fdt at 2026-09-01 (files in
          tests/_bigdata_cache/longitude), WSO at 2019-07-02; Stonyhurst (default).
- dates:  HMI_polfil at 2012-11-13, 2015-03-20, 2019-07-02, 2024-05-10, 2026-09-01, Carrington and Stonyhurst.
- ai:     AI synoptic maps (custom FITS) at 2012-11-13, 2015-03-20, 2019-07-02, Carrington, against HMI_polfil.

    python tests/grid_scaled_surface_diffusion/campaign_gsd.py            # run everything, then plot
    python tests/grid_scaled_surface_diffusion/campaign_gsd.py --reuse    # plot from the saved runs

Outputs: campaign/figures/*.png and campaign/summary.json next to this script; the .dat files, the pipeline figures
and the run arrays (.npz) in tests/_outputs/grid_scaled_surface_diffusion/campaign/.
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from coconut_tools.magnetogram import GSD_filter as F
from coconut_tools.magnetogram import grid_scaled_surface_diffusion as gsd

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(HERE)
CAMPAIGN = os.path.join(HERE, "campaign")
FIGDIR = os.path.join(CAMPAIGN, "figures")
OUTDIR = os.path.join(TESTS, "_outputs", "grid_scaled_surface_diffusion", "campaign")
RUNDIR = os.path.join(OUTDIR, "runs")
CACHE_2026 = os.path.join(TESTS, "_bigdata_cache", "longitude")
CACHE = os.path.join(TESTS, "_bigdata_cache", "grid_scaled_surface_diffusion")
MESH = r"C:\Users\luisl\Documents\Travail\COCONUT\Meshes\BCindependent6.CFmesh"
AI_DIR = r"C:\Users\luisl\Documents\Travail\COCONUT\AI_magnetogram"

DATE_2026 = "2026-09-01T00:00:00"
TYPES = [("HMI_polfil", DATE_2026), ("HMI_small", DATE_2026), ("HMI_hourly", DATE_2026),
         ("GONG_mrzqs", DATE_2026), ("GONG_mrbqs", DATE_2026), ("ADAPT", DATE_2026), ("HMI_fdt", DATE_2026),
         ("WSO", "2019-07-02T12:00:00")]
DATES = ["2012-11-13T12:00:00", "2015-03-20T12:00:00", "2019-07-02T12:00:00", "2024-05-10T12:00:00", DATE_2026]
AI_MAPS = {"2012-11-13T12:04:00": "aisyn121113t1204c2130_186.fits",
           "2015-03-20T11:54:00": "aisyn150320t1154c2161_038.fits",
           "2019-07-02T12:04:00": "aisyn190702t1204c2219_260.fits"}

# capture the GSD stages of each run (input map after the longitude rotation, processed map, grid)
_last = {}
_filter = F.filter_radial_field_gsd


def _capture(Br, phi, theta, surface, **kw):
    Bm, grid, info = _filter(Br, phi, theta, surface, **kw)
    _last.update(Br=np.asarray(Br), phi=np.asarray(phi), theta=np.asarray(theta), Bm=Bm, grid=grid)
    return Bm, grid, info


F.filter_radial_field_gsd = _capture


def run(key, map_type, date, frame, custom=None):
    """One pipeline run; saves the stages to RUNDIR/key.npz and returns the metadata row."""
    out = os.path.join(OUTDIR, key)
    cache = CACHE_2026 if date == DATE_2026 else CACHE
    cfg = {
        "date": date, "map_type": map_type.lower(), "write_map": True, "show_map": True, "visu_type": "sinlat",
        "carrington": frame == "carrington", "rotate_to_stonyhurst": frame == "stonyhurst",
        "flux_correct": False, "resize": False, "output_dir": out, "download_dir": cache,
        "output_path_fig": os.path.join(out, key + ".png"), "mesh": MESH,
    }
    if custom is not None:
        cfg["custom_magnetogram"] = custom
    _last.clear()
    t0 = time.time()
    r = F.process_config(cfg)[0]
    seconds = time.time() - t0
    surface = F.read_mesh_surface(MESH, "Inlet")
    nodes = F.node_values(_last["Bm"], _last["grid"], surface)
    lf = r["local_file"]
    row = {
        "key": key, "map_type": map_type, "date": date, "frame": frame, "custom": custom,
        "effective_date": str(r["effective_date"]), "rotation_angle": r["rotation_angle"],
        "local_file": [os.path.basename(x) for x in lf] if isinstance(lf, list) else os.path.basename(lf),
        "dat": r["output_name"], "figure": r["figure_path"], "seconds": round(seconds, 1),
        "raw_shape": list(_last["Br"].shape), "gsd_info": r["gsd_info"],
    }
    np.savez_compressed(os.path.join(RUNDIR, key + ".npz"), Br=_last["Br"], phi=_last["phi"], theta=_last["theta"],
                        Bm=_last["Bm"], tc=_last["grid"]["theta"], pc=_last["grid"]["phi"],
                        te=_last["grid"]["theta_edges"], pe=_last["grid"]["phi_edges"], nodes=nodes)
    fl = r["gsd_info"]["fluxes"]
    print("%-28s %5.1fs  raw peak %7.1f G  processed peak %6.2f G  unsigned %.3e -> %.3e Mx  angle %s" % (
        key, seconds, fl["raw"]["peak_G"], fl["processed"]["peak_G"], fl["raw"]["unsigned_flux_Mx"],
        fl["processed"]["unsigned_flux_Mx"], r["rotation_angle"]))
    return row


def load(key):
    return dict(np.load(os.path.join(RUNDIR, key + ".npz")))


# ---------------------------------------------------------------------------------------------- figures
def _lonlat(ax):
    ax.set_xlim(0, 360)
    ax.set_ylim(-90, 90)
    ax.set_xticks(range(0, 361, 90))
    ax.set_yticks(range(-90, 91, 45))
    ax.tick_params(labelsize=8)


def _raw_mesh(d):
    """Edges of the input map for pcolormesh, continuous across a longitude seam."""
    lon = np.degrees(np.unwrap(d["phi"]))
    if lon[0] > 180.0:
        lon = lon - 360.0
    dl = np.median(np.diff(lon))
    lon_e = np.concatenate([lon - 0.5 * dl, [lon[-1] + 0.5 * dl]])
    from coconut_tools.magnetogram.core.coordinates import theta_cell_edges
    lat_e = 90.0 - np.degrees(theta_cell_edges(d["theta"]))
    return lon_e, lat_e


def plot_raw(ax, d, title):
    lon_e, lat_e = _raw_mesh(d)
    v = np.nanpercentile(np.abs(d["Br"]), 99.5)
    for shift in (0.0, 360.0, -360.0):     # wrap a seam into [0, 360]
        m = ax.pcolormesh(lon_e + shift, lat_e, d["Br"], cmap="RdBu_r", vmin=-v, vmax=v, rasterized=True)
    ax.set_title(title, fontsize=9)
    _lonlat(ax)
    return m


def plot_processed(ax, d, title, vmax=None, contour=True):
    v = np.abs(d["Bm"]).max() if vmax is None else vmax
    m = ax.pcolormesh(np.degrees(d["pe"]), 90 - np.degrees(d["te"]), d["Bm"], cmap="RdBu_r", vmin=-v, vmax=v,
                      rasterized=True)
    if contour:
        ax.contour(np.degrees(d["pc"]), 90 - np.degrees(d["tc"]), d["Bm"], levels=[0.0], colors="k", linewidths=0.4)
    ax.set_title(title, fontsize=9)
    _lonlat(ax)
    return m


def fig_types(rows, path, keys):
    n = len(keys)
    fig, axs = plt.subplots(n, 2, figsize=(11, 2.35 * n), constrained_layout=True)
    for i, k in enumerate(keys):
        row = rows[k]
        d = load(k)
        m = plot_raw(axs[i, 0], d, "%s input (%d x %d), clipped at p99.5" % (row["map_type"], *d["Br"].shape))
        fig.colorbar(m, ax=axs[i, 0], label="Br [G]", pad=0.01)
        m = plot_processed(axs[i, 1], d, "%s after GSD (peak %.1f G)" % (row["map_type"], np.abs(d["Bm"]).max()))
        fig.colorbar(m, ax=axs[i, 1], label="Br [G]", pad=0.01)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_dates(rows, path):
    fig, axs = plt.subplots(len(DATES), 2, figsize=(11, 2.35 * len(DATES)), constrained_layout=True)
    for i, date in enumerate(DATES):
        dc, ds = load("dates_%s_carrington" % date[:10]), load("dates_%s_stonyhurst" % date[:10])
        v = max(np.abs(dc["Bm"]).max(), np.abs(ds["Bm"]).max())
        angle = rows["dates_%s_stonyhurst" % date[:10]]["rotation_angle"]
        m = plot_processed(axs[i, 0], dc, "%s Carrington" % date[:10], vmax=v)
        plot_processed(axs[i, 1], ds, "%s Stonyhurst (lon = Carrington - %.1f deg)" % (date[:10], angle), vmax=v)
        fig.colorbar(m, ax=axs[i, :], label="Br [G]", pad=0.01)
    for ax in axs[-1]:
        ax.set_xlabel("longitude [deg]")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def frame_consistency(date):
    """Stonyhurst node values against the Carrington map sampled at lon + angle (should agree)."""
    dc, ds = load("dates_%s_carrington" % date[:10]), load("dates_%s_stonyhurst" % date[:10])
    surface = F.read_mesh_surface(MESH, "Inlet")
    xyz = surface["xyz"]
    th = np.arccos(np.clip(xyz[:, 2], -1, 1))
    ph = np.arctan2(xyz[:, 1], xyz[:, 0])
    return dc, ds, th, ph


def fig_spheres(rows, date, path):
    """Carrington and Stonyhurst node values on the mesh, from the same 4 longitudes."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    surface = F.read_mesh_surface(MESH, "Inlet")
    tris = [surface["xyz"][f] for f in surface["faces"]]
    vals = {fr: load("dates_%s_%s" % (date[:10], fr))["nodes"] for fr in ("carrington", "stonyhurst")}
    lim = max(np.percentile(np.abs(v), 99.5) for v in vals.values())
    cmap = plt.get_cmap("RdBu_r")
    views = [(0, 0, "x axis (lon 0)"), (0, 90, "lon 90"), (0, 180, "lon 180"), (0, 270, "lon 270")]
    fig = plt.figure(figsize=(12, 6.2))
    for r_i, fr in enumerate(("carrington", "stonyhurst")):
        face = np.array([vals[fr][f].mean() for f in surface["faces"]])
        colors = cmap(np.clip(0.5 + 0.5 * face / lim, 0, 1))
        for c_i, (el, az, name) in enumerate(views):
            ax = fig.add_subplot(2, 4, 4 * r_i + c_i + 1, projection="3d")
            ax.add_collection3d(Poly3DCollection(tris, facecolors=colors, edgecolors="none"))
            for s in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
                s(-1, 1)
            ax.set_box_aspect((1, 1, 1), zoom=1.45)
            ax.set_proj_type("ortho")
            ax.view_init(elev=el, azim=az)
            ax.set_axis_off()
            ax.set_title(("%s\n" % fr.capitalize() if c_i == 0 else "\n") + name, fontsize=10)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-lim, lim))
    fig.colorbar(sm, ax=fig.axes, label="Br [G]", shrink=0.7, extend="both")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_ai(rows, path):
    keys = list(AI_MAPS)
    fig, axs = plt.subplots(len(keys), 3, figsize=(15, 2.5 * len(keys)), constrained_layout=True)
    stats = []
    for i, date in enumerate(keys):
        dh = load("ai_%s_hmi" % date[:10])
        da = load("ai_%s_ai" % date[:10])
        v = max(np.abs(dh["Bm"]).max(), np.abs(da["Bm"]).max())
        m = plot_processed(axs[i, 0], dh, "%s HMI polfil after GSD" % date[:10], vmax=v)
        plot_processed(axs[i, 1], da, "%s AI synoptic map after GSD" % date[:10], vmax=v)
        fig.colorbar(m, ax=axs[i, :2], label="Br [G]", pad=0.01)
        diff = {k: da[k] for k in ("pe", "te", "pc", "tc")}
        diff["Bm"] = da["Bm"] - dh["Bm"]
        m = plot_processed(axs[i, 2], diff, "AI - HMI", vmax=v, contour=False)
        fig.colorbar(m, ax=axs[i, 2], label="Br [G]", pad=0.01)
        r = float(np.corrcoef(dh["nodes"], da["nodes"])[0, 1])
        stats.append({"date": date, "node_correlation": r})
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return stats


def make_figures(rows):
    os.makedirs(FIGDIR, exist_ok=True)
    type_keys = ["types_%s" % t for t, _ in TYPES]
    fig_types(rows, os.path.join(FIGDIR, "types_1.png"), type_keys[:4])
    fig_types(rows, os.path.join(FIGDIR, "types_2.png"), type_keys[4:])
    fig_dates(rows, os.path.join(FIGDIR, "dates_carrington_vs_stonyhurst.png"))
    fig_spheres(rows, "2024-05-10", os.path.join(FIGDIR, "spheres_2024-05-10.png"))
    consistency = []
    for date in DATES:
        dc, ds, th, ph = frame_consistency(date)
        angle = np.radians(rows["dates_%s_stonyhurst" % date[:10]]["rotation_angle"])
        expect = gsd.bilinear_to_points(dc["Bm"], dc["tc"], dc["pc"], th, ph + angle)
        d = ds["nodes"] - expect
        unshifted = ds["nodes"] - dc["nodes"]
        consistency.append({
            "date": date, "rotation_angle": float(np.degrees(angle)),
            "rms_rel_shifted": float(np.sqrt((d**2).mean() / (expect**2).mean())),
            "rms_rel_unshifted": float(np.sqrt((unshifted**2).mean() / (expect**2).mean())),
            "max_abs_shifted_G": float(np.abs(d).max()),
        })
    ai_stats = fig_ai(rows, os.path.join(FIGDIR, "ai_vs_hmi.png"))
    return consistency, ai_stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reuse", action="store_true", help="plot from the saved runs")
    args = ap.parse_args()
    for d in (CAMPAIGN, FIGDIR, OUTDIR, RUNDIR, CACHE):
        os.makedirs(d, exist_ok=True)
    summary_path = os.path.join(CAMPAIGN, "summary.json")
    if args.reuse:
        with open(summary_path) as f:
            rows = {r["key"]: r for r in json.load(f)["runs"]}
    else:
        rows, failures = {}, []
        jobs = [("types_%s" % t, t, date, "stonyhurst", None) for t, date in TYPES]
        jobs += [("dates_%s_%s" % (date[:10], fr), "HMI_polfil", date, fr, None)
                 for date in DATES for fr in ("carrington", "stonyhurst")]
        for date, name in AI_MAPS.items():
            jobs.append(("ai_%s_hmi" % date[:10], "HMI_polfil", date, "carrington", None))
            jobs.append(("ai_%s_ai" % date[:10], "custom", date, "carrington", os.path.join(AI_DIR, name)))
        for job in jobs:
            try:
                rows[job[0]] = run(*job)
            except Exception as exc:
                print("FAILED %s: %s: %s" % (job[0], type(exc).__name__, exc))
                failures.append({"key": job[0], "error": "%s: %s" % (type(exc).__name__, exc)})
        with open(summary_path, "w") as f:
            json.dump({"runs": list(rows.values()), "failures": failures}, f, indent=1, default=str)
    consistency, ai_stats = make_figures(rows)
    with open(summary_path) as f:
        summary = json.load(f)
    summary["frame_consistency"] = consistency
    summary["ai_vs_hmi"] = ai_stats
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(json.dumps({"frame_consistency": consistency, "ai_vs_hmi": ai_stats}, indent=1))


if __name__ == "__main__":
    main()
