"""
Units and plasma conventions shared by coconut-tools (COCONUT and EUHFORIA).

All conversions between COCONUT code units, SI/cgs units and the EUHFORIA
boundary convention should go through this module, so that every tool uses
the same constants and the same definition of temperature and number density.

1. COCONUT normalisation
------------------------
COCONUT solves the ideal MHD equations in dimensionless form. The reference
values are

    rho_ref = 1.67e-13 kg/m^3
    B_ref   = 2.2e-4 T              (2.2 G)
    V_ref   = B_ref / sqrt(mu0 * rho_ref)  = 480248 m/s
    P_ref   = rho_ref * V_ref**2 = B_ref**2 / mu0 = 0.03851 Pa
    L_ref   = 1 Rsun

A CFmesh state is [rho, Vx, Vy, Vz, Bx, By, Bz, P, phi] in these units
(phi is the divergence-cleaning variable, unit V_ref * B_ref).

2. COCONUT temperature (mu = 1.27)
----------------------------------
The MHD equations only involve rho and P. The temperature is only defined in the
source terms (radiative losses, thermal conduction), with the convention

    rho = mu * mp * n_H                  (mu = 1.27: mass per H nucleus, H + He)
    P   = 2 * n_H * kB * T               (protons + electrons)
    ->  T_COCONUT = mu * mp * P / (2 * rho * kB)

i.e. a mean mass per particle of mu/2 ~ 0.635 mp.

3. EUHFORIA convention (pure hydrogen)
--------------------------------------
EUHFORIA reads `number_density` n and `temperature` T from the boundary .dat
files and uses

    rho = 0.5 * mp * n                   (n = n_p + n_e, total particle density)
    P   = n * kB * T

4. COCONUT -> EUHFORIA coupling
-------------------------------
The mean mass per particle differs (0.635 mp vs 0.5 mp), so rho, P and T cannot
all be preserved. Only rho and P enter the MHD equations, so they are preserved
exactly:

    n_EUHFORIA = rho / (0.5 * mp) = 2 * rho / mp
    T_EUHFORIA = P / (n_EUHFORIA * kB) = T_COCONUT / 1.27

Multiply a temperature read from a .dat file or from EUHFORIA output by 1.27
to compare it with COCONUT temperatures.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Physical constants (SI, CODATA)
# ---------------------------------------------------------------------------
PROTON_MASS = 1.67262192e-27      # kg
KB = 1.380649e-23                 # J/K
MU0 = 4.0e-7 * np.pi              # H/m
AU = 149597870700.0               # m

# Solar radius used by COCONUT as length unit [m]
RSUN_M = 6.955e8
# Solar radius used for the EUHFORIA boundary sphere: 1 AU = 215 Rsun,
# so that 21.5 Rsun = 0.1 AU exactly [m]
RSUN_EUHFORIA_M = AU / 215.0

# ---------------------------------------------------------------------------
# COCONUT reference values (code units -> SI)
# ---------------------------------------------------------------------------
RHO_REF = 1.67e-13                # kg/m^3
B_REF = 2.2e-4                    # T
V_REF = 480248.0                  # m/s   (= B_REF / sqrt(MU0 * RHO_REF))
P_REF = 0.03851                   # Pa    (= B_REF**2 / MU0)
PHI_REF = V_REF * B_REF           # V/m   (divergence-cleaning variable)

# Same reference values in cgs / practical units
RHO_REF_CGS = RHO_REF * 1.0e-3    # g/cm^3
B_REF_GAUSS = B_REF * 1.0e4       # G
V_REF_KMS = V_REF * 1.0e-3        # km/s
P_REF_CGS = P_REF * 10.0          # Ba = dyn/cm^2

# ---------------------------------------------------------------------------
# Plasma conventions
# ---------------------------------------------------------------------------
MU_COCONUT = 1.27                 # mass per H nucleus [mp], with P = 2 n_H kB T
MU_EUHFORIA = 0.5                 # mass per particle [mp], with P = n kB T


# ---------------------------------------------------------------------------
# COCONUT (SI) helpers
# ---------------------------------------------------------------------------
def coconut_temperature(rho, pressure):
    """COCONUT temperature T = mu * mp * P / (2 * rho * kB).

    Args:
        rho: Mass density [kg/m^3].
        pressure: Thermal pressure [Pa].

    Returns:
        Temperature [K].
    """
    return MU_COCONUT * PROTON_MASS * pressure / (2.0 * rho * KB)


def coconut_pressure(rho, temperature):
    """Inverse of :func:`coconut_temperature`: P = 2 * rho * kB * T / (mu * mp) [Pa]."""
    return 2.0 * rho * KB * temperature / (MU_COCONUT * PROTON_MASS)


def coconut_state_to_si(state):
    """Convert CFmesh states [rho, Vx, Vy, Vz, Bx, By, Bz, P, (phi)] to SI.

    Args:
        state: Array of shape (N, >=8) in COCONUT code units.

    Returns:
        dict with rho [kg/m^3], V (N, 3) [m/s], B (N, 3) [T], P [Pa],
        T [K] (COCONUT convention) and, if present, phi [V/m].
    """
    state = np.asarray(state, dtype=float)
    rho = state[:, 0] * RHO_REF
    pressure = state[:, 7] * P_REF
    out = {
        "rho": rho,
        "V": state[:, 1:4] * V_REF,
        "B": state[:, 4:7] * B_REF,
        "P": pressure,
        "T": coconut_temperature(rho, pressure),
    }
    if state.shape[1] > 8:
        out["phi"] = state[:, 8] * PHI_REF
    return out


def coconut_temperature_code(rho_code, pressure_code):
    """COCONUT temperature [K] directly from code-unit rho and P."""
    return coconut_temperature(rho_code * RHO_REF, pressure_code * P_REF)


# ---------------------------------------------------------------------------
# EUHFORIA helpers
# ---------------------------------------------------------------------------
def euhforia_number_density(rho):
    """EUHFORIA number density n = rho / (0.5 * mp) [m^-3] from rho [kg/m^3]."""
    return rho / (MU_EUHFORIA * PROTON_MASS)


def euhforia_mass_density(number_density):
    """EUHFORIA mass density rho = 0.5 * mp * n [kg/m^3] from n [m^-3]."""
    return MU_EUHFORIA * PROTON_MASS * number_density


def euhforia_temperature(rho, pressure):
    """EUHFORIA temperature T = P / (n * kB) [K], with n = rho / (0.5 * mp)."""
    return pressure / (euhforia_number_density(rho) * KB)


def euhforia_pressure(number_density, temperature):
    """EUHFORIA pressure P = n * kB * T [Pa]."""
    return number_density * KB * temperature


def euhforia_to_coconut_temperature(temperature_euhforia):
    """Convert an EUHFORIA temperature to the COCONUT convention (x 1.27)."""
    return temperature_euhforia * MU_COCONUT / (2.0 * MU_EUHFORIA)


def coconut_to_euhforia_temperature(temperature_coconut):
    """Convert a COCONUT temperature to the EUHFORIA convention (/ 1.27), same rho and P."""
    return temperature_coconut * (2.0 * MU_EUHFORIA) / MU_COCONUT
