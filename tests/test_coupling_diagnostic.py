from pathlib import Path

import numpy as np
import pytest

from coconut_tools.toheliosphere.coupling_diagnostic import (
    _alignment,
    _induction_consistency,
    diagnose_coupling,
)
from coconut_tools.tools import units


def _uniform_maps(nb_th: int = 181, nb_phi: int = 360) -> dict:
    """Coupling-sphere maps with zero fields on a (clt, lon) grid."""
    clt = np.linspace(0.01, np.pi - 0.01, nb_th)
    lon = np.linspace(0.01, 2.0 * np.pi - 0.01, nb_phi)
    zeros = np.zeros((nb_th, nb_phi))
    maps = {k: zeros.copy() for k in ("vr", "vclt", "vlon", "br", "bclt", "blon")}
    maps["clt"], maps["lon"] = clt, lon
    return maps


def test_induction_radial_fields_are_steady():
    """Purely radial v and B give E = 0, hence dBr/dt = 0."""
    maps = _uniform_maps()
    clt2 = maps["clt"][:, None] + 0.0 * maps["lon"][None, :]
    maps["vr"] += 4.0e5
    maps["br"] += 1.0e-7 * np.cos(clt2)

    out = _induction_consistency(maps, r_coupling=21.5)

    assert np.allclose(out["e_clt"], 0.0)
    assert np.allclose(out["e_lon"], 0.0)
    assert np.allclose(out["dbr_dt"], 0.0)


def test_induction_matches_analytic_curl():
    """v = vr r_hat, B = -b0 sin(clt) clt_hat gives E_lon = -(v x B)_lon = vr*b0 sin(clt)
    and dBr/dt = -(curl E)_r = -2 vr b0 cos(clt) / r."""
    maps = _uniform_maps()
    clt = maps["clt"]
    vr, b0, r_c = 4.0e5, 1.0e-7, 21.5
    maps["vr"] += vr
    maps["bclt"] += -b0 * np.sin(clt)[:, None]

    out = _induction_consistency(maps, r_coupling=r_c)

    expected = -2.0 * vr * b0 * np.cos(clt)[:, None] / (r_c * units.RSUN_M)
    inner = slice(2, -2)  # one-sided differences at the first/last rows
    assert np.allclose(out["e_lon"], vr * b0 * np.sin(clt)[:, None])
    assert np.allclose(out["dbr_dt"][inner], np.broadcast_to(expected, out["dbr_dt"].shape)[inner],
                       rtol=1e-3, atol=1e-3 * np.abs(expected).max())


def test_alignment_parallel_and_corotation():
    """v // B (both sectors) gives zero misalignment; removing Omega x r is accounted for."""
    maps = _uniform_maps()
    clt2 = maps["clt"][:, None] + 0.0 * maps["lon"][None, :]
    lon2 = maps["lon"][None, :] + 0.0 * maps["clt"][:, None]
    sector = np.where(np.cos(lon2) >= 0, 1.0, -1.0)
    # B along a direction varying on the sphere, v' = 4e5 * unit(B) * sign(Br)
    br = sector * 1.0e-7
    bt = 0.1e-7 * np.sin(2 * clt2) * np.cos(lon2)
    bp = -0.08e-7 * np.sin(clt2) * sector
    bn = np.sqrt(br**2 + bt**2 + bp**2)
    maps.update(br=br, bclt=bt, blon=bp,
                vr=4.0e5 * np.abs(br) / bn, vclt=4.0e5 * bt * sector / bn, vlon=4.0e5 * bp * sector / bn)

    out = _alignment(maps, r_rsun=21.5)
    assert np.allclose(out["sin_vb"], 0.0, atol=1e-12)
    assert out["corr_clt"] == pytest.approx(1.0, abs=1e-9)
    assert out["corr_lon"] == pytest.approx(1.0, abs=1e-9)

    # Same flow written in a frame rotating at -Omega: omega_frame = -Omega recovers v'
    omega = 2.865e-6
    r_m = 21.5 * units.RSUN_M
    maps["vlon"] = maps["vlon"] + omega * r_m * np.sin(clt2)
    assert np.median(_alignment(maps, r_rsun=21.5)["sin_vb"]) > 0.05
    assert np.allclose(_alignment(maps, r_rsun=21.5, omega_frame=omega)["sin_vb"], 0.0, atol=1e-12)


@pytest.mark.bigdata
def test_diagnose_coupling(big_cfmesh_path: Path):
    """Full diagnostic on the reference CFmesh: report and figures are written."""
    # Persistent output directory (not cleaned by pytest)
    outdir = Path(__file__).parent / "_outputs" / "coupling_diagnostic" / "reference"
    outdir.mkdir(parents=True, exist_ok=True)

    res = diagnose_coupling(str(big_cfmesh_path), str(outdir), r_coupling=21.5)

    for name in ("coupling_report.txt", "coupling_maps.png", "critical_surfaces.png",
                 "radial_profiles.png", "induction_check.png", "boundary_origin.png"):
        path = outdir / name
        assert path.exists(), f"{name} was not created"
        assert path.stat().st_size > 0, f"{name} is empty"

    # 8-input mode (default): the reference solution is causally valid, but its tangential
    # components are not aligned (v' not // B), so only the alignment check fails
    assert res["status"] == "FAIL"
    failed = [c[1] for c in res["checks"] if c[0] == "FAIL"]
    assert failed == ["Flow along the field (v' // B)"], failed
    report = (outdir / "coupling_report.txt").read_text(encoding="utf-8")
    assert "Target        : 8-input" in report
    assert "4-input mode" in report  # advice of the failed check

    # 4-input mode: tangential checks are informative only, no hard failure
    res4 = diagnose_coupling(str(big_cfmesh_path), str(outdir / "four_inputs"), r_coupling=21.5,
                             eight_inputs=False, radial_scan=False)
    assert res4["status"] in ("PASS", "WARN")
    statuses = {c[1]: c[0] for c in res4["checks"]}
    assert statuses["Flow along the field (v' // B)"] == "INFO"
    assert statuses["Steady Br: curl(-v x B)_r ~ 0"] == "INFO"

    assert -1.0 <= res["alignment"]["corr_clt"] <= 1.0
    assert np.all(np.isfinite(res["scan"]["sin_vb"]))

    scan = res["scan"]
    assert scan is not None
    i_c = np.argmin(np.abs(scan["r"] - 21.5))
    assert scan["corr_e_clt"][i_c] == pytest.approx(1.0, abs=1e-6)
    assert scan["corr_e_lon"][i_c] == pytest.approx(1.0, abs=1e-6)
