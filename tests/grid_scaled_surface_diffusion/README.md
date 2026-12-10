# Grid-scaled surface diffusion: run on a real magnetogram

`run_gsd.py` runs `src/coconut_tools/magnetogram/grid_scaled_surface_diffusion.py` on a real synoptic map and a
COCONUT mesh, then plots each stage. It is not a pytest test (no `test_` prefix): it needs the network (JSOC
download) and a mesh file outside the repository.

```bash
python tests/grid_scaled_surface_diffusion/run_gsd.py                                  # CR 2219, BCindependent6
python tests/grid_scaled_surface_diffusion/run_gsd.py --cr 2219 --mesh path/to/mesh.CFmesh --trs Inlet
```

What it does:
1. Runs the script from the command line, as a user would (`--cr 2219 --mesh ...`). The `.dat` file and its
   `_summary.txt` go to `tests/_outputs/grid_scaled_surface_diffusion/`, and the FITS file to
   `tests/_bigdata_cache/grid_scaled_surface_diffusion/` (both git-ignored).
2. Reads the `.dat` file back, checks that its nodes are the mesh nodes, and compares its values with a recomputation
   using the module functions (`max_abs_diff_dat_vs_recomputed_code_units` in `summary.json`, 0 expected).
3. Plots the stages and six diffusivity settings.

Outputs:

| Path | Content |
|---|---|
| `figures/stages.png` | raw map, 0.5 deg remap, diffused and flux-balanced map (black line: Br = 0), and the values at the mesh nodes read from the `.dat` |
| `figures/zoom_active_region.png` | zoom on the strongest region of the processed map: raw with the processed neutral line, processed, and a longitude cut (raw / remapped / processed) |
| `figures/mesh_sphere.png` | mesh faces coloured by the mean of their node values, from 4 longitudes and both poles |
| `figures/diffusivity_variants.png` | factor 0.125 / 0.25 / 0.5 / 1 with the mesh spacing H, and `--grid-nu` at 0.5 and 1 deg, common scale |
| `summary.json` | the script summary, timings, peaks and fluxes of every variant |

Results for HMI polar-filled CR 2219 on `BCindependent6.CFmesh` (Inlet: 20480 triangles, 10242 nodes, H = 2.007
deg, run of the script about 12 s):

| Stage | Peak \|Br\| [G] | Unsigned flux [Mx] | Net / unsigned |
|---|---|---|---|
| raw map | 788 | 2.72e23 | 2.7e-3 |
| remap 0.5 deg | 376 | 2.25e23 | 3.2e-3 |
| diffused + balanced (factor 0.5) | 18.6 | 6.74e22 | 1.6e-16 |
| mesh faces (mean of node values) | 17.4 | 6.64e22 | 7.1e-5 |

| Diffusivity | Peak \|Br\| [G] | Unsigned flux [Mx] |
|---|---|---|
| factor 0.125 (mesh H) | 31.5 | 8.61e22 |
| factor 0.25 (mesh H) | 24.7 | 7.57e22 |
| factor 0.5 (mesh H, default) | 18.6 | 6.74e22 |
| factor 1.0 (mesh H) | 13.0 | 6.12e22 |
| `--grid-nu`, factor 0.5, res 0.5 deg | 94.4 | 1.22e23 |
| `--grid-nu`, factor 0.5, res 1 deg | 31.9 | 8.76e22 |

## Test campaign of `GSD_filter.py`

`campaign_gsd.py` runs the pipeline version (`GSD_filter.process_config`) on 24 cases: 8 products (HMI polfil,
small, hourly, GONG mrzqs, mrbqs, ADAPT, HMI fdt at 2026-09-01, WSO at 2019-07-02), HMI polfil at 5 dates in
Carrington and Stonyhurst, and 3 AI synoptic maps against HMI polfil. `--reuse` re-plots from the saved runs.

| Path | Content |
|---|---|
| `campaign/figures/` | input vs processed maps per product, Carrington vs Stonyhurst per date, mesh spheres, AI vs HMI |
| `campaign/summary.json` | every run (files, rotation angle, `gsd_info`), frame consistency, AI/HMI correlations |
| `campaign/GSD_test_campaign.pptx` | the results as slides (English) |

Main results: all 24 runs pass; Stonyhurst node values equal the Carrington map shifted by the rotation angle to
0.03-0.36 % rms; AI and HMI boundaries correlate at r = 0.79-0.94 with unsigned flux within 8 %.

## Diffusivity note

With `--grid-nu` the smoothing follows the processing grid, not the mesh: at 0.5 deg the map keeps structures far
smaller than the 2 deg mesh spacing, which the mesh cannot represent.
