#!/usr/bin/env python3
"""Run grid_scaled_surface_diffusion.py on a real magnetogram and a COCONUT mesh, and make figures.

Not a pytest test (no test_ prefix). Steps:
1. Runs the script end to end (command line) on HMI polar-filled CR 2219 and the mesh: writes the .dat file and
   its _summary.txt in tests/_outputs/grid_scaled_surface_diffusion/.
2. Re-runs the processing with the module functions to plot each stage and a few diffusivity settings.

    python tests/grid_scaled_surface_diffusion/run_gsd.py
    python tests/grid_scaled_surface_diffusion/run_gsd.py --cr 2219 --mesh path/to/mesh.CFmesh

The FITS file goes to tests/_bigdata_cache/grid_scaled_surface_diffusion/, the figures to figures/ next to this
script, and summary.json lists the fluxes of every run.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from coconut_tools.magnetogram import grid_scaled_surface_diffusion as gsd
from coconut_tools.magnetogram.core.coordinates import spherical_pixel_areas, theta_cell_edges
from coconut_tools.magnetogram.io.readers import read_magnetogram

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(HERE)
SCRIPT = os.path.join(os.path.dirname(TESTS), 'src', 'coconut_tools', 'magnetogram',
                      'grid_scaled_surface_diffusion.py')
CACHE = os.path.join(TESTS, '_bigdata_cache', 'grid_scaled_surface_diffusion')
OUTDIR = os.path.join(TESTS, '_outputs', 'grid_scaled_surface_diffusion')
FIGDIR = os.path.join(HERE, 'figures')
DEFAULT_MESH = r'C:\Users\luisl\Documents\Travail\COCONUT\Meshes\BCindependent6.CFmesh'


def lonlat_edges(te, pe):
    return np.degrees(pe), 90. - np.degrees(te)


def show(ax, Br, te, pe, vmax, title, cmap='RdBu_r'):
    lon, lat = lonlat_edges(te, pe)
    m = ax.pcolormesh(lon, lat, Br, cmap=cmap, vmin=-vmax, vmax=vmax, shading='flat', rasterized=True)
    ax.set_title(title, fontsize=9)
    ax.set_xlim(0, 360)
    ax.set_ylim(-90, 90)
    ax.set_xticks(range(0, 361, 60))
    ax.set_yticks(range(-90, 91, 30))
    return m


def contour0(ax, Br, tc, pc, **kw):
    ax.contour(np.degrees(pc), 90. - np.degrees(tc), Br, levels=[0.], **kw)


def fig_stages(raw, te_raw, pe_raw, Brr, Bm, tc, pc, te, pe, br_nodes, xyz, cr, path):
    fig, axs = plt.subplots(2, 2, figsize=(13, 7), constrained_layout=True)
    m = show(axs[0, 0], raw, te_raw, pe_raw, 100., 'raw HMI polfil CR %d (clipped at 100 G)' % cr)
    fig.colorbar(m, ax=axs[0, 0], label='Br [G]')
    m = show(axs[0, 1], Brr, te, pe, 100., 'flux-preserving remap to %.2g deg (clipped at 100 G)'
             % np.degrees(te[1] - te[0]))
    fig.colorbar(m, ax=axs[0, 1], label='Br [G]')
    v = np.abs(Bm).max()
    m = show(axs[1, 0], Bm, te, pe, v, 'diffused (t = 1) + flux balance, black: Br = 0')
    contour0(axs[1, 0], Bm, tc, pc, colors='k', linewidths=0.6)
    fig.colorbar(m, ax=axs[1, 0], label='Br [G]')
    lon = np.degrees(np.mod(np.arctan2(xyz[:, 1], xyz[:, 0]), 2*np.pi))
    lat = 90. - np.degrees(np.arccos(np.clip(xyz[:, 2], -1, 1)))
    sc = axs[1, 1].scatter(lon, lat, c=br_nodes*gsd.B_UNIT, s=4, cmap='RdBu_r', vmin=-v, vmax=v, rasterized=True)
    axs[1, 1].set_title('%d mesh nodes (values read back from the .dat)' % lon.size, fontsize=9)
    axs[1, 1].set_xlim(0, 360)
    axs[1, 1].set_ylim(-90, 90)
    axs[1, 1].set_xticks(range(0, 361, 60))
    axs[1, 1].set_yticks(range(-90, 91, 30))
    fig.colorbar(sc, ax=axs[1, 1], label='Br [G]')
    for ax in axs.flat:
        ax.set_xlabel('Carrington longitude [deg]')
        ax.set_ylabel('latitude [deg]')
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_zoom(raw, te_raw, pe_raw, Brr, Bm, tc, pc, te, pe, path, half=25.):
    """Zoom on the strongest region of the processed map, and a longitude cut through it."""
    i, j = np.unravel_index(np.argmax(np.abs(Bm)), Bm.shape)
    lon0, lat0 = np.degrees(pc[j]), 90. - np.degrees(tc[i])
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)
    m = show(axs[0], raw, te_raw, pe_raw, 300., 'raw (clipped at 300 G), black: Br = 0 after processing')
    contour0(axs[0], Bm, tc, pc, colors='k', linewidths=0.8)
    fig.colorbar(m, ax=axs[0], label='Br [G]')
    v = np.abs(Bm).max()
    m = show(axs[1], Bm, te, pe, v, 'processed')
    contour0(axs[1], Bm, tc, pc, colors='k', linewidths=0.8)
    fig.colorbar(m, ax=axs[1], label='Br [G]')
    for ax in axs[:2]:
        ax.set_xlim(lon0 - half, lon0 + half)
        ax.set_ylim(lat0 - half, lat0 + half)
        ax.set_xticks(np.arange(np.ceil((lon0 - half)/10)*10, lon0 + half, 10))
        ax.set_yticks(np.arange(np.ceil((lat0 - half)/10)*10, lat0 + half, 10))
        ax.set_xlabel('Carrington longitude [deg]')
        ax.set_ylabel('latitude [deg]')
        ax.axhline(lat0, color='g', lw=0.8, ls='--')
    # cut along the latitude of the peak
    lon_raw = np.degrees(0.5*(pe_raw[1:] + pe_raw[:-1]))
    th_raw = 0.5*(te_raw[1:] + te_raw[:-1])
    ir = np.argmin(np.abs(th_raw - tc[i]))
    axs[2].plot(lon_raw, raw[ir], color='0.6', lw=0.6, label='raw')
    axs[2].plot(np.degrees(pc), Brr[i], color='C0', lw=1., label='remapped')
    axs[2].plot(np.degrees(pc), Bm[i], color='C3', lw=1.6, label='processed')
    axs[2].set_xlim(lon0 - 2*half, lon0 + 2*half)
    axs[2].set_ylim(-1.2*np.abs(Brr[i]).max(), 1.2*np.abs(Brr[i]).max())
    axs[2].set_xlabel('Carrington longitude [deg]')
    axs[2].set_ylabel('Br [G]')
    axs[2].set_title('cut at latitude %.1f deg (green dashed line)' % lat0, fontsize=9)
    axs[2].legend(fontsize=8)
    ins = axs[2].inset_axes([0.62, 0.06, 0.35, 0.3])
    ins.plot(np.degrees(pc), Bm[i], color='C3', lw=1.)
    ins.axhline(0, color='k', lw=0.4)
    ins.set_xlim(lon0 - 2*half, lon0 + 2*half)
    ins.tick_params(labelsize=6)
    ins.set_title('processed, own scale', fontsize=6)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return lon0, lat0


def fig_variants(variants, tc, pc, te, pe, path, v=20.):
    n = len(variants)
    fig, axs = plt.subplots((n + 1)//2, 2, figsize=(13, 3.4*((n + 1)//2)), constrained_layout=True)
    for ax, r in zip(axs.flat, variants):
        m = show(ax, r['Bm'], te, pe, v, '%s: peak %.1f G, unsigned flux %.2e Mx'
                 % (r['label'], np.abs(r['Bm']).max(), r['unsigned']))
        contour0(ax, r['Bm'], tc, pc, colors='k', linewidths=0.4)
    for ax in axs.flat[n:]:
        ax.axis('off')
    fig.colorbar(m, ax=axs, label='Br [G] (common scale, clipped at %g G)' % v, shrink=0.6)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_sphere(xyz, loc, br_nodes, path):
    """Mesh faces coloured by the mean of their node values, seen from 4 directions."""
    tris = [xyz[fc] for fc in loc]
    val = np.array([br_nodes[fc].mean() for fc in loc])*gsd.B_UNIT
    v = 10.
    cmap = plt.get_cmap('RdBu_r')
    colors = cmap(np.clip(0.5 + 0.5*val/v, 0., 1.))
    views = [(0, 0, 'lon 0'), (0, 120, 'lon 120'), (0, 240, 'lon 240'), (0, 315, 'lon 315'),
             (90, 0, 'north pole'), (-90, 0, 'south pole')]
    fig = plt.figure(figsize=(18, 3.8))
    for k, (el, az, name) in enumerate(views):
        ax = fig.add_subplot(1, len(views), k + 1, projection='3d')
        ax.add_collection3d(Poly3DCollection(tris, facecolors=colors, edgecolors='none'))
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
        ax.set_box_aspect((1, 1, 1), zoom=1.7)
        ax.set_proj_type('ortho')
        ax.view_init(elev=el, azim=az)
        ax.set_axis_off()
        ax.set_title(name, fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-v, v))
    fig.colorbar(sm, ax=fig.axes, label='Br [G], face mean of the node values (clipped at %g G)' % v, shrink=0.8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--cr', type=int, default=2219)
    ap.add_argument('--mesh', default=DEFAULT_MESH)
    ap.add_argument('--trs', default='Inlet')
    args = ap.parse_args()
    for d in (CACHE, OUTDIR, FIGDIR):
        os.makedirs(d, exist_ok=True)
    out_dat = os.path.join(OUTDIR, 'map_hmi_polfil_cr%d_gsd.dat' % args.cr)
    summary = {'cr': args.cr, 'mesh': os.path.abspath(args.mesh), 'trs': args.trs}

    # 1. end-to-end run of the script, as a user would run it
    t0 = time.time()
    cmd = [sys.executable, SCRIPT, '--cr', str(args.cr), '--download-dir', CACHE, '--mesh', args.mesh,
           '--trs', args.trs, out_dat]
    print(' '.join(cmd))
    subprocess.run(cmd, check=True)
    summary['cli_seconds'] = round(time.time() - t0, 1)
    with open(os.path.splitext(out_dat)[0] + '_summary.txt') as f:
        summary['cli_summary'] = f.read().splitlines()

    # 2. stages, with the module functions
    fits_path = os.path.join(CACHE, 'hmi.Synoptic_Mr_polfil.%d.fits' % args.cr)
    raw, Th, Ph = read_magnetogram(fits_path, 'custom', carrington=True)
    gsd.quiet_coconut_tools()
    th_r, ph_r = Th[:, 0], Ph[0, :]
    te_raw = theta_cell_edges(th_r)
    dph = np.median(np.diff(ph_r))
    pe_raw = np.concatenate([ph_r - 0.5*dph, [ph_r[-1] + 0.5*dph]])
    area_r = spherical_pixel_areas(th_r, ph_r, raw.shape)

    ids, xyz, faces = gsd.read_cfmesh_surface(args.mesh, args.trs)
    af, anode, loc = gsd.face_areas(ids, xyz, faces)
    H = np.sqrt(4*np.pi/ids.size)
    res = 0.5
    nu_mesh = 0.5*2.*H**2
    Bm, Brr, tc, pc, te, pe = gsd.process(raw, th_r, ph_r, res, 0.5, nu_mesh)
    area_m = gsd.cell_areas(te, pe)

    # values written by the script, read back
    dat = np.loadtxt(out_dat, skiprows=2)
    if dat.shape != (ids.size, 4) or np.abs(dat[:, :3] - xyz).max() > 1e-12:
        raise SystemExit('the .dat nodes do not match the mesh nodes')
    br_nodes = dat[:, 3]
    br_check = gsd.bilinear_to_points(Bm, tc, pc, np.arccos(np.clip(xyz[:, 2], -1, 1)),
                                      np.arctan2(xyz[:, 1], xyz[:, 0]))/gsd.B_UNIT
    summary['max_abs_diff_dat_vs_recomputed_code_units'] = float(np.abs(br_check - br_nodes).max())

    fig_stages(raw, te_raw, pe_raw, Brr, Bm, tc, pc, te, pe, br_nodes, xyz, args.cr,
               os.path.join(FIGDIR, 'stages.png'))
    lon0, lat0 = fig_zoom(raw, te_raw, pe_raw, Brr, Bm, tc, pc, te, pe, os.path.join(FIGDIR, 'zoom_active_region.png'))
    summary['zoom_center_lon_lat_deg'] = [round(float(lon0), 2), round(float(lat0), 2)]
    fig_sphere(xyz, loc, br_nodes, os.path.join(FIGDIR, 'mesh_sphere.png'))

    # 3. diffusivity settings
    variants = []
    settings = [('factor 0.125 (mesh H)', 0.125, 0.125*2*H**2),
                ('factor 0.25 (mesh H)', 0.25, 0.25*2*H**2),
                ('factor 0.5 (mesh H, default)', 0.5, nu_mesh),
                ('factor 1.0 (mesh H)', 1.0, 2*H**2),
                ('--grid-nu, factor 0.5, res 0.5 deg', 0.5, None),
                ('--grid-nu, factor 0.5, res 1 deg', 0.5, 'res1')]
    for label, factor, nu in settings:
        t0 = time.time()
        if nu == 'res1':
            B, _, tc1, pc1, te1, pe1 = gsd.process(raw, th_r, ph_r, 1.0, factor, None)
            # put on the 0.5 deg grid for a common plot
            B = gsd.bilinear_to_points(B, tc1, pc1, *[g.ravel() for g in np.meshgrid(tc, pc, indexing='ij')]
                                       ).reshape(Bm.shape)
        else:
            B, *_ = gsd.process(raw, th_r, ph_r, res, factor, nu)
        unsigned = float(np.sum(np.abs(B)*area_m)*gsd.RSUN_CM**2)
        lcut = None if not isinstance(nu, float) else 0.5*(np.sqrt(1. + 4./nu) - 1.)
        variants.append({'label': label, 'Bm': B, 'unsigned': unsigned})
        summary.setdefault('variants', []).append({
            'label': label, 'nu': nu if isinstance(nu, float) else None, 'l_1_over_e': lcut,
            'peak_G': float(np.abs(B).max()), 'unsigned_flux_Mx': unsigned,
            'net_flux_Mx': float(np.sum(B*area_m)*gsd.RSUN_CM**2), 'seconds': round(time.time() - t0, 1)})
        print('%-40s peak %6.2f G, unsigned %.3e Mx' % (label, np.abs(B).max(), unsigned))
    fig_variants(variants, tc, pc, te, pe, os.path.join(FIGDIR, 'diffusivity_variants.png'))

    summary['raw_unsigned_flux_Mx'] = float(np.sum(np.abs(raw)*area_r)*gsd.RSUN_CM**2)
    summary['remapped_unsigned_flux_Mx'] = float(np.sum(np.abs(Brr)*area_m)*gsd.RSUN_CM**2)
    summary['mesh_H_deg'] = float(np.degrees(H))
    with open(os.path.join(HERE, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print('figures in', FIGDIR)


if __name__ == '__main__':
    main()
