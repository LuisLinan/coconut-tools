"""A Carrington CFmesh rotated by create_dat must match its Stonyhurst twin."""

from pathlib import Path

import numpy as np
import pytest

from coconut_tools.toheliosphere.create_dat import (
    compute_carrington_to_heeq_angle,
    create_boundary_fromcfmesh,
)
from coconut_tools.tools.rotation_angle import compute_carrington_central_meridian

DATE = "2012-07-12T23:54:00"
KEYS = ["vr", "vp", "vt", "number_density", "temperature", "Br", "Bp", "Bt"]


def _rotz(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _write_cfmesh(path: Path, nodes: np.ndarray, states: np.ndarray) -> None:
    """Minimal CFmesh: one degenerate prism (6 x the same node) per state."""
    n = nodes.shape[0]
    with open(path, "w") as f:
        f.write("!NB_DIM 3\n!NB_EQ 9\n")
        f.write(f"!NB_ELEM {n}\n!LIST_ELEM \n")
        for i in range(n):
            f.write(" ".join([str(i)] * 6) + f" {i}\n")
        f.write("!LIST_NODE \n")
        np.savetxt(f, nodes, fmt="%.17e")
        f.write("!LIST_STATE 1\n")
        np.savetxt(f, states, fmt="%.17e")
        f.write("!END\n")


def _read_dat(path: Path) -> dict[str, np.ndarray]:
    lines = Path(path).read_text().splitlines()
    out = {}
    starts = [lines.index(k) for k in KEYS] + [len(lines)]
    lon_start = lines.index("Longitude grid points:")
    out["lon"] = np.array(lines[lon_start + 1:starts[0]], dtype=float)
    for key, a, b in zip(KEYS, starts[:-1], starts[1:]):
        out[key] = np.array(lines[a + 1:b], dtype=float)
    return out


def _stonyhurst_mesh(rng: np.random.Generator, rad: float, n: int = 3000):
    """Points in a shell around ``rad`` with smooth, longitude-dependent fields."""
    r = rad * rng.uniform(0.96, 1.04, n)
    clt = np.arccos(rng.uniform(-1.0, 1.0, n))
    lon = rng.uniform(0.0, 2.0 * np.pi, n)
    xyz = np.column_stack(
        (r * np.sin(clt) * np.cos(lon), r * np.sin(clt) * np.sin(lon), r * np.cos(clt))
    )
    # Vectors: radial + azimuthal parts with an asymmetric longitude pattern.
    er = xyz / r[:, None]
    ephi = np.column_stack((-np.sin(lon), np.cos(lon), np.zeros(n)))
    eclt = np.column_stack(
        (np.cos(clt) * np.cos(lon), np.cos(clt) * np.sin(lon), -np.sin(clt))
    )
    pattern = np.cos(lon - 0.7) + 0.5 * np.sin(2.0 * lon) * np.sin(clt)
    V = ((1.0 + 0.3 * pattern)[:, None] * er + 0.1 * pattern[:, None] * ephi
         + 0.05 * np.sin(lon + 0.3)[:, None] * eclt)
    B = ((0.01 * pattern)[:, None] * er - 0.002 * np.cos(clt)[:, None] * ephi
         + 0.003 * np.cos(2.0 * lon)[:, None] * eclt)
    rho = 1e-4 * (1.0 + 0.2 * pattern)
    P = 1e-3 * (1.0 + 0.1 * pattern)
    states = np.column_stack((rho, V, B, P, np.zeros(n)))
    return xyz, states


def test_carrington_cfmesh_rotated_matches_stonyhurst_cfmesh(tmp_path: Path):
    rad, nb_th, nb_phi, eps = 21.5, 24, 48, 0.01
    xyz_hgs, states_hgs = _stonyhurst_mesh(np.random.default_rng(1), rad)

    # Same corona, in Carrington: lon_car = lon_hgs + L0 (rotate points and vectors).
    angle = compute_carrington_to_heeq_angle(DATE)
    R = _rotz(np.radians(angle))
    xyz_car = xyz_hgs @ R.T
    states_car = states_hgs.copy()
    states_car[:, 1:4] = states_hgs[:, 1:4] @ R.T
    states_car[:, 4:7] = states_hgs[:, 4:7] @ R.T

    _write_cfmesh(tmp_path / "hgs.CFmesh", xyz_hgs, states_hgs)
    _write_cfmesh(tmp_path / "car.CFmesh", xyz_car, states_car)

    create_boundary_fromcfmesh(
        str(tmp_path / "hgs.CFmesh"), DATE, rad, nb_th, nb_phi, eps,
        str(tmp_path / "hgs.dat"), full_output=True,
    )
    create_boundary_fromcfmesh(
        str(tmp_path / "car.CFmesh"), DATE, rad, nb_th, nb_phi, eps,
        str(tmp_path / "car.dat"), full_output=True, rotation_angle_deg=angle,
    )
    hgs = _read_dat(tmp_path / "hgs.dat")
    car = _read_dat(tmp_path / "car.dat")

    np.testing.assert_array_equal(hgs["lon"], car["lon"])
    for key in KEYS:
        scale = np.max(np.abs(hgs[key]))
        np.testing.assert_allclose(car[key], hgs[key], rtol=0, atol=1e-8 * scale, err_msg=key)

    # Without the rotation the Carrington file is genuinely different.
    create_boundary_fromcfmesh(
        str(tmp_path / "car.CFmesh"), DATE, rad, nb_th, nb_phi, eps,
        str(tmp_path / "car_raw.dat"), full_output=True,
    )
    raw = _read_dat(tmp_path / "car_raw.dat")
    assert not np.allclose(raw["Br"], hgs["Br"], atol=1e-3 * np.max(np.abs(hgs["Br"])))


def test_carrington_to_heeq_angle_is_l0():
    assert compute_carrington_to_heeq_angle(DATE) == pytest.approx(
        compute_carrington_central_meridian(DATE)
    )
