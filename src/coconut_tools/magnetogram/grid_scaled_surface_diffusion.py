#!/usr/bin/env python3
"""Grid-scaled surface-diffusion of a synoptic magnetogram for the COCONUT inner boundary.

The script makes the B_r boundary file (.dat) of a COCONUT finite-volume case from a raw synoptic magnetogram and
the mesh file:
1. Flux-preserving remap to a uniform theta-phi grid of RES degrees.
2. Surface diffusion dB_r/dt = div(nu grad B_r) to t = 1, with nu = FACTOR (H^2 + H^2). H = sqrt(4 pi / N) is the
   mean spacing of the N inner-boundary nodes, so the smoothing scale follows the mesh.
3. Multiplicative flux balance, which keeps the neutral lines in place.
4. Bilinear interpolation to the inner-boundary nodes.

The method is based on the map processing that Predictive Science Inc. (PSI) describes for the MAS model in
Caplan et al. 2021 (arXiv:2102.05618, Sec. 3) and Caplan et al. 2025 (arXiv:2501.06377, Eq. 7 and Sec. 6.3), and
on their open code at github.com/predsci: OFT (psi_map_prep.py, psi_remap_mm.py) and HipFT (hipft.f90, grid-based
diffusion and balance_flux). PSI uses the latitude-dependent nu = FACTOR (dth^2 + (dph sin th)^2) of its theta-phi
grid. The COCONUT boundary is a nearly uniform triangulated sphere, so the script uses one value. This script is an
independent implementation, not PSI's code.

Input:
- --cr N downloads hmi.Synoptic_Mr_polfil.N.fits from JSOC, or --fits F.fits reads a synoptic FITS map (tested with
  HMI polar-filled maps).
- --mesh: an ASCII .CFmesh file whose inner boundary (--trs, default Inlet) lies on the unit sphere (tested with the
  COCONUT meshes of levels 5 to 7).

Output:
- OUT.dat: "x y z B_r" at each boundary node, B_r in units of 2.2 G, in the Carrington frame of the map. The node 
  coordinates are copied from the mesh, so COCONUT reads each value without interpolation during the run.
- OUT_summary.txt: the settings, the mesh spacing, peak |B_r| and fluxes.

Options:
- --factor F: diffusivity factor (default 0.5).
- --res R: spacing of the grid on which the diffusion is solved, in degrees (default 0.5). R should be at most H/2.
- --nu-scale H: gives the spacing H in degrees by hand instead of the mesh value.
- --grid-nu: uses the latitude-dependent nu = FACTOR (dth^2 + (dph sin th)^2) of the RES grid instead of the mesh
  value, as for a MAS-like theta-phi grid. RES then sets the smoothing and must be given.

Examples:
  grid_scaled_surface_diffusion.py --cr 2219 --mesh corona.CFmesh map_hmi_polfil_cr2219_gsd.dat
  grid_scaled_surface_diffusion.py --fits hmi.Synoptic_Mr_polfil.2219.fits --mesh corona.CFmesh out.dat --res 0.5

Requirements: python 3, numpy, scipy, astropy, sunpy, coconut-tools (FITS reader and download; tested with 1.1.0).

Author: Rayan Dhib, December 2026.
"""
import argparse
import itertools
import logging
import os

import numpy as np
from scipy import sparse
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import splu

from coconut_tools.magnetogram.core.coordinates import spherical_pixel_areas, theta_cell_edges
from coconut_tools.magnetogram.io.readers import read_magnetogram

RSUN_CM = 6.957e10
B_UNIT = 2.2   # code unit of the magnetic field in G


def quiet_coconut_tools():
    """Set the coconut-tools loggers to WARNING."""
    for name in list(logging.Logger.manager.loggerDict):
        if name.startswith('coconut_tools'):
            logging.getLogger(name).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------------------------- input
def download_polfil(cr, outdir):
    """Download hmi.Synoptic_Mr_polfil.CR.fits into OUTDIR with coconut-tools (skipped if the file is there)."""
    from sunpy.coordinates.sun import carrington_rotation_time
    from coconut_tools.magnetogram.io.downloads import generate_output_and_map_names
    quiet_coconut_tools()
    date = carrington_rotation_time(cr + 0.5).isot[:19]
    _, path = generate_output_and_map_names(date, 'HMI_polfil', outdir)
    return path


def read_cfmesh_surface(path, trs):
    """Read the faces of the TRS named TRS and the node coordinates of an ASCII CFmesh.
    Returns (node IDs of the TRS, sorted; their coordinates; list of the faces as lists of node IDs)."""
    faces, coords, nb_nodes, found = [], None, None, False
    with open(path) as f:
        for line in f:
            if not line.startswith('!'):
                continue
            key = line.split()
            if key[0] == '!NB_DIM' and int(key[1]) != 3:
                raise SystemExit('%s: NB_DIM is %s, the script needs a 3D mesh' % (path, key[1]))
            if key[0] == '!NB_NODES':
                nb_nodes = int(key[1])
            elif key[0] == '!TRS_NAME' and len(key) > 1 and key[1] == trs:
                found = True
                # one !NB_GEOM_ENTS line with the size of each TR, then one face list for all TRs
                ntr = int(next(f).split()[1])                       # !NB_TRs
                sizes = [int(x) for x in next(f).split()[1:]]       # !NB_GEOM_ENTS n_1 .. n_ntr
                if len(sizes) != ntr:
                    raise SystemExit('%s: TRS %s has %d TRs but %d sizes' % (path, trs, ntr, len(sizes)))
                for expected in ('!GEOM_TYPE', '!LIST_GEOM_ENT'):
                    if not next(f).startswith(expected):
                        raise SystemExit('%s: TRS %s, %s line not found' % (path, trs, expected))
                for _ in range(sum(sizes)):
                    v = next(f).split()                             # nNodes nStates nodeIDs stateIDs
                    k = int(v[0])
                    faces.append([int(x) for x in v[2:2 + k]])
            elif key[0] == '!LIST_NODE':
                coords = np.loadtxt(itertools.islice(f, nb_nodes), ndmin=2)
    if not found:
        raise SystemExit('%s: no TRS named %s' % (path, trs))
    if coords is None or coords.shape != (nb_nodes, 3):
        raise SystemExit('%s: node list not read (binary CFmesh or wrong NB_NODES)' % path)
    counts = set(len(fc) for fc in faces)
    if not counts <= {3, 4}:
        raise SystemExit('%s: TRS %s has faces with %s nodes; only 3 or 4 are supported' % (path, trs, sorted(counts)))
    ids = np.unique(np.concatenate([np.asarray(fc) for fc in faces]))
    return ids, coords[ids], faces


def face_areas(ids, xyz, faces):
    """Flat face areas (a quad is split into two triangles), the node areas (sum of 1/n of each adjacent face with
    n nodes) and the faces as local node indices."""
    def tri(a, b, c):
        return 0.5*np.linalg.norm(np.cross(b - a, c - a), axis=-1)
    loc = [np.searchsorted(ids, fc) for fc in faces]
    af = np.empty(len(loc))
    anode = np.zeros(ids.size)
    for i, fc in enumerate(loc):
        p = xyz[fc]
        af[i] = tri(p[0], p[1], p[2]) + (tri(p[0], p[2], p[3]) if len(fc) == 4 else 0.)
        anode[fc] += af[i]/len(fc)
    return af, anode, loc


# ---------------------------------------------------------------------------------------------- processing
def overlap_matrix(e_in, e_out, period=None):
    """W[o, i] = length of the overlap of input interval i with output interval o (edges increasing)."""
    W = np.zeros((e_out.size - 1, e_in.size - 1))
    shifts = (0.,) if period is None else (-period, 0., period)
    for i in range(e_in.size - 1):
        for s in shifts:
            a, b = e_in[i] + s, e_in[i + 1] + s
            lo = np.maximum(a, e_out[:-1])
            hi = np.minimum(b, e_out[1:])
            W[:, i] += np.clip(hi - lo, 0., None)
    return W


def area_remap(Br, theta, phi, nth, nph):
    """Flux-preserving remap: each output cell is the area-weighted mean of the input pixels it overlaps.
    Input rows are colatitude centers (north to south), columns longitude centers; output is a uniform
    cell-centered grid. Returns (Br_out, theta_c, phi_c, theta_e, phi_e)."""
    te_in = theta_cell_edges(theta)                       # coconut-tools edges (exact for sine-latitude grids)
    dphi_in = np.median(np.diff(phi))
    pe_in = np.concatenate([phi - 0.5*dphi_in, [phi[-1] + 0.5*dphi_in]])
    te = np.linspace(0., np.pi, nth + 1)
    pe = np.linspace(0., 2*np.pi, nph + 1)
    Wt = overlap_matrix(-np.cos(te_in), -np.cos(te))      # overlap in mu = -cos(theta): area measure
    Wp = overlap_matrix(pe_in, pe, period=2*np.pi)
    area = np.diff(-np.cos(te))[:, None]*np.diff(pe)[None, :]
    out = (Wt @ Br @ Wp.T)/area
    return out, 0.5*(te[1:] + te[:-1]), 0.5*(pe[1:] + pe[:-1]), te, pe


def cell_areas(te, pe):
    return np.diff(-np.cos(te))[:, None]*np.diff(pe)[None, :]


def diffusion_operator(te, pe, factor, nu_const=None):
    """Finite-volume div(nu grad f) on the unit sphere, cell-centered uniform grid with edges te, pe.
    Returns (L, a): L symmetric, a the cell areas; da/dt = L f / a (flux sum(a f) conserved exactly).
    nu = factor*(dth^2 + (dph sin th)^2) (HipFT grid-based diffusivity), or nu_const if given."""
    nth, nph = te.size - 1, pe.size - 1
    dth, dph = te[1] - te[0], pe[1] - pe[0]
    tc = 0.5*(te[1:] + te[:-1])

    def nu(th):
        return np.full_like(th, nu_const) if nu_const is not None else factor*(dth**2 + (dph*np.sin(th))**2)

    a = cell_areas(te, pe).ravel()
    idx = np.arange(nth*nph).reshape(nth, nph)
    rows, cols, vals = [], [], []

    def couple(i1, i2, c):
        rows.extend([i1, i2, i1, i2])
        cols.extend([i2, i1, i1, i2])
        vals.extend([c, c, -c, -c])

    # theta faces (no flux through the poles)
    tf = te[1:-1]
    ct = nu(tf)*np.sin(tf)*dph/dth
    for i in range(nth - 1):
        couple(idx[i], idx[i + 1], np.full(nph, ct[i]))
    # phi faces (periodic): flux = nu (f_j+1 - f_j)/dph * dth/sin(theta_c) (midpoint rule; the exact
    # integral of dtheta/sin(theta) diverges on the ring next to the pole)
    cp = nu(tc)*dth/np.sin(tc)/dph
    for i in range(nth):
        couple(idx[i], np.roll(idx[i], -1), np.full(nph, cp[i]))
    rows = np.concatenate([np.atleast_1d(r) for r in rows])
    cols = np.concatenate([np.atleast_1d(c) for c in cols])
    vals = np.concatenate([np.atleast_1d(v) for v in vals])
    L = sparse.csc_matrix((vals, (rows, cols)), shape=(nth*nph, nth*nph))
    return L, a


def diffuse(f, L, a, t_end=1., nsteps=40):
    """Integrate a df/dt = L f to t_end: one backward Euler step, then BDF2 (both L-stable)."""
    dt = t_end/nsteps
    A = sparse.diags(a)
    be = splu((A - dt*L).tocsc())
    bdf = splu((A - (2./3.)*dt*L).tocsc())
    f0 = f.ravel().copy()
    f1 = be.solve(a*f0)
    for _ in range(nsteps - 1):
        f0, f1 = f1, bdf.solve(a*(4./3.*f1 - 1./3.*f0))
    return f1.reshape(f.shape)


def flux_balance_mult(Br, area):
    """Multiplicative flux balance as HipFT balance_flux: positive /= r, negative *= r, r = sqrt(|F+/F-|)."""
    fp = np.sum(np.where(Br > 0, Br, 0.)*area)
    fm = np.sum(np.where(Br < 0, Br, 0.)*area)
    r = np.sqrt(abs(fp/fm))
    return np.where(Br > 0, Br/r, Br*r)


def process(Br_raw, theta, phi, res, factor, nu_const=None):
    """Remap to the RES grid, diffusion to t = 1, multiplicative flux balance.
    Returns (processed Br, remapped Br, theta centers, phi centers, theta edges, phi edges)."""
    nth, nph = int(round(180./res)), int(round(360./res))
    Brr, tc, pc, te, pe = area_remap(Br_raw, theta, phi, nth, nph)
    L, a = diffusion_operator(te, pe, factor, nu_const)
    Brd = diffuse(Brr, L, a)
    area = cell_areas(te, pe)
    return flux_balance_mult(Brd, area), Brr, tc, pc, te, pe


def bilinear_to_points(Br, tc, pc, theta_pts, phi_pts):
    """Bilinear interpolation on the processing grid (periodic in phi; pole values = ring means, as MAS sets them)."""
    tt = np.concatenate([[0.], tc, [np.pi]])
    pp = np.concatenate([[pc[-1] - 2*np.pi], pc, [pc[0] + 2*np.pi]])
    F = np.vstack([np.full(Br.shape[1], Br[0].mean()), Br, np.full(Br.shape[1], Br[-1].mean())])
    F = np.hstack([F[:, -1:], F, F[:, :1]])
    itp = RegularGridInterpolator((tt, pp), F)
    return itp(np.stack([theta_pts, np.mod(phi_pts, 2*np.pi)], 1))


def write_dat(path, xyz, br):
    with open(path, 'w') as g:
        g.write('1 \n!PHOTOSPHERE %d \n' % len(br))
        for p, v in zip(xyz, br):
            g.write('%.16e %.16e %.16e %.16e \n' % (p[0], p[1], p[2], v))


def flux_line(name, Br, area):
    """Peak |Br| (G), unsigned and net flux (Mx) of Br (G) on cells of the given areas (unit sphere)."""
    unsigned = np.sum(np.abs(Br)*area)*RSUN_CM**2
    net = np.sum(Br*area)*RSUN_CM**2
    return '%s: peak |Br| %.2f G, unsigned flux %.4e Mx, net flux %.4e Mx (net/unsigned %.2e)' % (
        name, np.abs(Br).max(), unsigned, net, net/unsigned)


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Grid-scaled surface-diffusion of a synoptic magnetogram: '
                                             'COCONUT .dat boundary file at the inner-boundary nodes of a CFmesh.')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--cr', type=int, help='Carrington rotation: download the HMI polar-filled synoptic map')
    src.add_argument('--fits', help='synoptic magnetogram FITS file')
    ap.add_argument('--mesh', required=True, help='ASCII CFmesh of the case')
    ap.add_argument('out', help='output .dat file')
    ap.add_argument('--trs', default='Inlet', help='name of the inner-boundary TRS (default Inlet)')
    ap.add_argument('--factor', type=float, default=0.5, help='diffusivity factor (default 0.5)')
    ap.add_argument('--res', type=float, help='spacing of the processing grid in degrees (default 0.5)')
    nu_mode = ap.add_mutually_exclusive_group()
    nu_mode.add_argument('--nu-scale', type=float, help='spacing H in degrees for nu = FACTOR (H^2 + H^2), '
                                                        'instead of the mesh value')
    nu_mode.add_argument('--grid-nu', action='store_true', help='nu = FACTOR (dth^2 + (dph sin th)^2) of the RES grid')
    ap.add_argument('--download-dir', default='.', help='folder for the downloaded FITS file (default .)')
    args = ap.parse_args()
    if args.grid_nu and args.res is None:
        ap.error('--grid-nu needs --res: the RES grid then sets the smoothing')
    res = 0.5 if args.res is None else args.res
    out = []

    # magnetogram
    fits_path = download_polfil(args.cr, args.download_dir) if args.cr is not None else args.fits
    fits_path = os.path.abspath(fits_path)
    Br_raw, Th, Ph = read_magnetogram(fits_path, 'custom', carrington=True)
    quiet_coconut_tools()
    th_r, ph_r = Th[:, 0], Ph[0, :]
    area_r = spherical_pixel_areas(th_r, ph_r, Br_raw.shape)
    out.append('magnetogram %s (%d x %d pixels)' % (fits_path, Br_raw.shape[0], Br_raw.shape[1]))

    # mesh
    ids, xyz, faces = read_cfmesh_surface(args.mesh, args.trs)
    af, anode, loc = face_areas(ids, xyz, faces)
    r = np.linalg.norm(xyz, axis=1)
    H_mesh = np.sqrt(4*np.pi/ids.size)
    hn = np.degrees(np.sqrt(np.percentile(anode, [0, 50, 100])))
    out.append('mesh %s, TRS %s: %d faces, %d nodes, radius %.9f to %.9f, sum of face areas / 4 pi %.5f'
               % (os.path.abspath(args.mesh), args.trs, len(faces), ids.size, r.min(), r.max(), af.sum()/(4*np.pi)))
    out.append('node spacing sqrt(A_node): min %.3f, median %.3f, max %.3f deg; H = sqrt(4 pi / N_nodes) = %.3f deg'
               % (hn[0], hn[1], hn[2], np.degrees(H_mesh)))
    if np.abs(r - 1.).max() > 1e-6:
        out.append('WARNING: boundary nodes are up to %.2e away from r = 1 (the script expects the unit sphere)'
                   % np.abs(r - 1.).max())

    # diffusivity
    if args.grid_nu:
        nu_const = None
        out.append('nu = %g (dth^2 + (dph sin th)^2) of the %g deg grid (latitude-dependent)' % (args.factor, res))
    else:
        H = np.radians(args.nu_scale) if args.nu_scale else H_mesh
        nu_const = args.factor*2.*H**2
        out.append('nu = %g (H^2 + H^2), H = %.3f deg (%s): nu = %.4e; Y_lm damped by exp(-nu l(l+1)), 1/e at l = %.1f'
                   % (args.factor, np.degrees(H), 'given' if args.nu_scale else 'mesh', nu_const,
                      0.5*(np.sqrt(1. + 4./nu_const) - 1.)))
        if res > 0.5*np.degrees(H):
            out.append('WARNING: --res %g deg is larger than H/2 = %.3f deg; the diffusion is then less accurate'
                       % (res, 0.5*np.degrees(H)))
    out.append('processing grid %g deg, factor %g' % (res, args.factor))

    # processing
    Bm, Brr, tc, pc, te, pe = process(Br_raw, th_r, ph_r, res, args.factor, nu_const)
    area_m = cell_areas(te, pe)
    out.append(flux_line('raw map', Br_raw, area_r))
    out.append(flux_line('remapped', Brr, area_m))
    out.append(flux_line('processed', Bm, area_m))

    # boundary nodes
    tp, pp = np.arccos(np.clip(xyz[:, 2], -1., 1.)), np.arctan2(xyz[:, 1], xyz[:, 0])
    br_nodes = bilinear_to_points(Bm, tc, pc, tp, pp)
    br_faces = np.array([br_nodes[fc].mean() for fc in loc])
    out.append(flux_line('mesh faces (mean of the node values)', br_faces, af))
    out.append('nodes: peak |Br| %.2f G = %.4f code units' % (np.abs(br_nodes).max(), np.abs(br_nodes).max()/B_UNIT))
    write_dat(args.out, xyz, br_nodes/B_UNIT)
    out.append('wrote %s (%d points, Br in code units of %g G)' % (os.path.abspath(args.out), ids.size, B_UNIT))

    summary = os.path.splitext(args.out)[0] + '_summary.txt'
    with open(summary, 'w') as g:
        g.write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
