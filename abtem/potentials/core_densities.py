"""Frozen-core electron densities derived from atomic structure alone.

:class:`.ChargeDensityPotential` is given a valence-only electron density and adds
each atom's full nuclear charge `Z`. The core electrons that separate the two are
not represented anywhere, which leaves the cell carrying a net `+Nc` per atom. This
module supplies those core electrons without requiring an auxiliary DFT calculation
of any kind -- no GPAW, no VASP `POTCAR` -- so that the charge density handed to the
Poisson solve is neutral.

The core is modelled with Slater-screened hydrogenic orbitals. Core electrons are
tightly bound and very nearly transferable between chemical environments, so an
analytic atomic model is a good approximation for them in a way it would not be for
the valence density (which the caller supplies from a real calculation).

The model is least accurate for the outermost core shells -- the most diffuse, least
core-like ones, which also reach furthest into the bonding region -- and so degrades
with atomic number and with how much of the atom the frozen core covers. Slater's
rules are also non-relativistic, while a heavy element's inner shells contract
relativistically. Where accuracy matters for a heavy element, the remedy is not a
better model but a smaller frozen core: a pseudopotential keeping the semicore states
in the valence hands those shells to the DFT calculation. For molybdenum in MoS2,
modelling 36 core electrons leaves its projected potential 7.3% high against a
converged GPAW reference, against 2.2% when only 28 are modelled.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from ase.data import chemical_symbols

#: Bohr radius in Ångström.
_BOHR = 0.5291772105638411

#: Closed-shell (noble gas) electron counts.
_NOBLE_GAS_ELECTRONS = (0, 2, 10, 18, 36, 54, 86)

#: Subshells in *shell* order -- by principal quantum number, then angular momentum.
#: Frozen cores are filled this way rather than in Aufbau energy order: strontium's
#: 28-electron core is `[Ar]3d10`, whereas Aufbau ordering puts 4s before 3d and
#: would give `[Ar]4s2 3d8` instead.
_SUBSHELLS = tuple((n, l) for n in range(1, 8) for l in range(n))

#: Effective principal quantum numbers used by Slater's rules.
_N_STAR = {1: 1.0, 2: 2.0, 3: 3.0, 4: 3.7, 5: 4.0, 6: 4.2, 7: 4.3}


def conventional_core_electrons(symbol: str | int) -> int:
    """
    The number of core electrons a frozen-core pseudopotential conventionally uses
    for an element: the largest closed noble-gas shell strictly smaller than `Z`.

    This is only a default. Pseudopotentials that keep semicore states in the
    valence use a smaller core -- VASP's `Sr_sv` and `Ti_sv` have 28 and 12 core
    electrons, not the 36 and 18 this returns -- so a caller must always check the
    result against the valence-electron count the density itself integrates to, and
    fall back to an explicit value when they disagree.

    Parameters
    ----------
    symbol : str or int
        Chemical symbol or atomic number.

    Returns
    -------
    core_electrons : int
    """
    number = symbol if isinstance(symbol, (int, np.integer)) else chemical_symbols.index(symbol)
    return max(n for n in _NOBLE_GAS_ELECTRONS if n < number)


def core_configuration(core_electrons: int) -> tuple[tuple[int, int, int], ...]:
    """
    Fill subshells in shell order until `core_electrons` electrons are placed.

    Returns
    -------
    configuration : tuple of (n, l, occupancy)
    """
    configuration, remaining = [], int(core_electrons)
    for n, l in _SUBSHELLS:
        if remaining <= 0:
            break
        occupancy = min(2 * (2 * l + 1), remaining)
        configuration.append((n, l, occupancy))
        remaining -= occupancy
    if remaining > 0:
        raise ValueError(f"cannot place {core_electrons} electrons in the known subshells")
    return tuple(configuration)


#: Subshells in Madelung (n + l, then n) filling order.
_MADELUNG_ORDER = tuple(
    sorted(((n, l) for n in range(1, 8) for l in range(min(n, 4))), key=lambda nl: (sum(nl), nl[0]))
)

#: Ground-state configurations that deviate from Madelung filling, as the occupancies
#: that replace it (atomic number: {(n, l): occupancy}).
_MADELUNG_EXCEPTIONS = {
    24: {(4, 0): 1, (3, 2): 5},  # Cr
    29: {(4, 0): 1, (3, 2): 10},  # Cu
    41: {(5, 0): 1, (4, 2): 4},  # Nb
    42: {(5, 0): 1, (4, 2): 5},  # Mo
    44: {(5, 0): 1, (4, 2): 7},  # Ru
    45: {(5, 0): 1, (4, 2): 8},  # Rh
    46: {(5, 0): 0, (4, 2): 10},  # Pd
    47: {(5, 0): 1, (4, 2): 10},  # Ag
    57: {(4, 3): 0, (5, 2): 1},  # La
    58: {(4, 3): 1, (5, 2): 1},  # Ce
    64: {(4, 3): 7, (5, 2): 1},  # Gd
    78: {(6, 0): 1, (5, 2): 9},  # Pt
    79: {(6, 0): 1, (5, 2): 10},  # Au
    89: {(5, 3): 0, (6, 2): 1},  # Ac
    90: {(5, 3): 0, (6, 2): 2},  # Th
    91: {(5, 3): 2, (6, 2): 1},  # Pa
    92: {(5, 3): 3, (6, 2): 1},  # U
    93: {(5, 3): 4, (6, 2): 1},  # Np
    96: {(5, 3): 7, (6, 2): 1},  # Cm
    103: {(6, 2): 0, (7, 1): 1},  # Lr
}


@lru_cache(maxsize=None)
def ground_state_configuration(number: int) -> tuple[tuple[int, int, int], ...]:
    """
    The ground-state electron configuration of the neutral atom with atomic number
    `number` (up to 103): Madelung filling with the standard exceptions (Cr, Cu, Nb,
    Mo, Ru, Rh, Pd, Ag, La, Ce, Gd, Pt, Au, Ac, Th, Pa, U, Np, Cm, Lr).

    Returns
    -------
    configuration : tuple of (n, l, occupancy)
        In shell order, by principal quantum number and then angular momentum.
    """
    if not 1 <= number <= 103:
        raise ValueError(f"no ground-state configuration for Z = {number}")
    occupancies, remaining = {}, int(number)
    for n, l in _MADELUNG_ORDER:
        occupancies[(n, l)] = min(2 * (2 * l + 1), remaining)
        remaining -= occupancies[(n, l)]
    occupancies.update(_MADELUNG_EXCEPTIONS.get(number, {}))
    assert sum(occupancies.values()) == number, number
    return tuple((n, l, o) for (n, l), o in sorted(occupancies.items()) if o > 0)


def _slater_group(n: int, l: int) -> tuple[int, int]:
    """Slater's groups, in order: (1s)(2s,2p)(3s,3p)(3d)(4s,4p)(4d)(4f)(5s,5p)..."""
    return (n, 0 if l <= 1 else l)


def _slater_exponent(number: int, configuration, index: int) -> float:
    """
    The orbital exponent `(Z - S) / n*` of one subshell of `configuration`, with the
    screening constant `S` of Slater's rules.

    For an `ns` or `np` electron, every other electron of the same group
    contributes 0.35 (0.30 in 1s), each electron of the shell `n - 1` 0.85 and each
    electron of a lower shell 1.00; groups to the right of its own contribute
    nothing, in particular the `nd` and `nf` electrons of the same shell. For an `nd`
    or `nf` electron every electron of the same group contributes 0.35 and every
    electron of a group to its left 1.00.
    """
    n, l, _ = configuration[index]
    group = _slater_group(n, l)
    screening = 0.0
    for other, (n_other, l_other, occupancy) in enumerate(configuration):
        count = occupancy - 1 if other == index else occupancy
        group_other = _slater_group(n_other, l_other)
        if count <= 0 or group_other > group:
            continue
        if group_other == group:
            screening += count * (0.30 if n == 1 else 0.35)
        elif l >= 2:
            screening += count * 1.00
        elif n_other == n - 1:
            screening += count * 0.85
        else:
            screening += count * 1.00
    return max(number - screening, 0.3) / _N_STAR[n]


@lru_cache(maxsize=256)
def _radial_core_density(number: int, core_electrons: int):
    """`4 pi r^2 n(r)` for the frozen core, on a logarithmic grid in Ångström."""
    radius = np.geomspace(1e-5, 40.0, 5000)  # Bohr
    whole_atom = ground_state_configuration(number)
    density = np.zeros_like(radius)
    for n, l, occupancy in core_configuration(core_electrons):
        # the screening is that of the whole neutral atom in its ground state
        index = next(
            i for i, (n_i, l_i, _) in enumerate(whole_atom) if (n_i, l_i) == (n, l)
        )
        u = radius ** _N_STAR[n] * np.exp(-_slater_exponent(number, whole_atom, index) * radius)
        u /= np.sqrt(np.trapezoid(u**2, radius))
        density += occupancy * u**2
    return radius * _BOHR, density


def slater_core_form_factor(symbol: str | int, core_electrons: int, G) -> np.ndarray:
    """
    The `l = 0` spherical Fourier transform of an element's frozen-core electron
    density, from Slater-screened hydrogenic orbitals.

    Parameters
    ----------
    symbol : str or int
        Chemical symbol or atomic number.
    core_electrons : int
        Number of core electrons, `Z - ZVAL`.
    G : numpy.ndarray
        Angular wavenumbers [1 / Å] at which to evaluate the transform.

    Returns
    -------
    form_factor : numpy.ndarray
        In electrons, equal to `core_electrons` at `G = 0`.
    """
    number = symbol if isinstance(symbol, (int, np.integer)) else chemical_symbols.index(symbol)
    G = np.asarray(G, dtype=float)
    if core_electrons <= 0:
        return np.zeros_like(G)

    radius, density = _radial_core_density(int(number), int(core_electrons))
    Gr = np.multiply.outer(G, radius)
    form_factor = np.trapezoid(np.sinc(Gr / np.pi) * density, radius, axis=-1)
    # the radial quadrature sets the overall scale only approximately; the transform
    # must equal the core electron count at G = 0 by construction
    return form_factor * (core_electrons / form_factor.flat[0]) if form_factor.flat[0] else form_factor
