import numpy as np
import pytest

from abtem.core.constants import eps0
from abtem.potentials.core_densities import (
    _N_STAR,
    _slater_exponent,
    conventional_core_electrons,
    core_configuration,
    ground_state_configuration,
    slater_core_form_factor,
)

_BOHR = 0.5291772105638411


def _exponent(symbol, n, l):
    from ase.data import atomic_numbers

    number = atomic_numbers[symbol]
    configuration = ground_state_configuration(number)
    index = [(a, b) for a, b, _ in configuration].index((n, l))
    return _slater_exponent(number, configuration, index)


def test_conventional_core_is_the_largest_smaller_noble_gas():
    expected = {"H": 0, "B": 2, "N": 2, "O": 2, "S": 10, "Ti": 18, "Mo": 36}
    found = {symbol: conventional_core_electrons(symbol) for symbol in expected}
    assert found == expected


def test_cores_are_filled_by_shell_not_by_aufbau_energy():
    """A frozen core is filled by shell, so strontium's 28-electron core is
    [Ar]3d10. Aufbau energy ordering puts 4s before 3d and would give [Ar]4s2 3d8 --
    an error that puts Sr's core form factor ~98% off."""
    configuration = core_configuration(28)
    assert configuration[-1] == (3, 2, 10), configuration
    assert sum(occupancy for _, _, occupancy in configuration) == 28
    assert not any(n == 4 for n, _, _ in configuration)


def test_form_factor_is_the_core_electron_count_at_zero_and_decays():
    """f(0) is the core electron count, and f decays monotonically to below half
    of it by G = 60 / Å."""
    G = np.linspace(0.0, 60.0, 300)
    for symbol, core in [("B", 2), ("S", 10), ("Sr", 28), ("Mo", 36)]:
        f = slater_core_form_factor(symbol, core, G)
        assert f[0] == pytest.approx(core, rel=1e-6), symbol
        assert np.all(np.diff(f) < 1e-9), symbol
        assert f[-1] < 0.5 * core, symbol


def test_no_core_gives_no_correction():
    G = np.linspace(0.0, 50.0, 50)
    assert np.all(slater_core_form_factor("H", 0, G) == 0.0)


def test_heavier_cores_are_more_compact_in_real_space():
    """A heavier element's core is bound more tightly, so its form factor falls off
    more slowly in reciprocal space."""
    G = np.linspace(0.0, 60.0, 300)
    boron = slater_core_form_factor("B", 2, G) / 2
    sulphur = slater_core_form_factor("S", 10, G) / 10
    assert sulphur[-1] > boron[-1]


# Slater's rules by hand, as (Z, subshell, screening constant S, n*): the number of
# electrons in each weight class of the neutral ground-state atom.
#   Sr 3s/3p: 7 x 0.35 + 8 x 0.85 + 2 x 1.00 (the 3d, 4s, 4p, 5s lie to the right: 0)
#   Ti 3s/3p: the same shells, Z = 22;  Mo 3s/3p: Z = 42
#   Mo 4s/4p: 7 x 0.35 + 18 x 0.85 + 10 x 1.00 (the 4d, 5s lie to the right)
#   Sr 3d:    9 x 0.35 + 18 x 1.00 (everything to the left, nothing to the right)
#   S 3p:     5 x 0.35 + 8 x 0.85 + 2 x 1.00 (Z_eff = 5.45, the textbook value)
#   Fe 3d:    5 x 0.35 + 18 x 1.00 (the 4s2 lie to the right)
#   Cr 4s:    0 x 0.35 + 13 x 0.85 + 10 x 1.00 (3d5 4s1: the 3d5 are in shell n - 1)
#   Mo 4d:    4 x 0.35 + 36 x 1.00 (4d5 5s1; every lower group, 4s and 4p included)
_SLATER_BY_HAND = [
    ("Sr", 3, 0, 7 * 0.35 + 8 * 0.85 + 2 * 1.00),
    ("Sr", 3, 1, 7 * 0.35 + 8 * 0.85 + 2 * 1.00),
    ("Ti", 3, 0, 7 * 0.35 + 8 * 0.85 + 2 * 1.00),
    ("Mo", 3, 1, 7 * 0.35 + 8 * 0.85 + 2 * 1.00),
    ("Mo", 4, 0, 7 * 0.35 + 18 * 0.85 + 10 * 1.00),
    ("Mo", 4, 1, 7 * 0.35 + 18 * 0.85 + 10 * 1.00),
    ("Sr", 3, 2, 9 * 0.35 + 18 * 1.00),
    ("S", 3, 1, 5 * 0.35 + 8 * 0.85 + 2 * 1.00),
    ("Fe", 3, 2, 5 * 0.35 + 18 * 1.00),
    ("Cr", 4, 0, 13 * 0.85 + 10 * 1.00),
    ("Mo", 4, 2, 4 * 0.35 + 36 * 1.00),
    ("C", 1, 0, 0.30),
]


@pytest.mark.parametrize("symbol, n, l, screening", _SLATER_BY_HAND)
def test_slater_exponents_follow_slaters_rules(symbol, n, l, screening):
    from ase.data import atomic_numbers

    expected = (atomic_numbers[symbol] - screening) / _N_STAR[n]
    assert _exponent(symbol, n, l) == pytest.approx(expected, abs=1e-9)


def test_slater_exponents_reproduce_the_textbook_values():
    # Z_eff / n* quoted for the 3s/3p shells of Sr, Ti and Mo and the 4s/4p of Mo
    assert _exponent("Sr", 3, 0) == pytest.approx(8.92, abs=5e-3)
    assert _exponent("Ti", 3, 0) == pytest.approx(3.58, abs=5e-3)
    assert _exponent("Mo", 3, 0) == pytest.approx(10.25, abs=5e-3)
    assert _exponent("Mo", 4, 0) == pytest.approx(3.85, abs=5e-3)


def test_ground_states_are_real_not_filled_in_shell_order():
    def occupancy(symbol, n, l):
        from ase.data import atomic_numbers

        configuration = ground_state_configuration(atomic_numbers[symbol])
        return {(a, b): o for a, b, o in configuration}.get((n, l), 0)

    assert occupancy("Ti", 3, 2) == 2 and occupancy("Ti", 4, 0) == 2
    assert (occupancy("Cr", 3, 2), occupancy("Cr", 4, 0)) == (5, 1)
    assert (occupancy("Cu", 3, 2), occupancy("Cu", 4, 0)) == (10, 1)
    assert (occupancy("Mo", 4, 2), occupancy("Mo", 5, 0)) == (5, 1)
    assert (occupancy("Pd", 4, 2), occupancy("Pd", 5, 0)) == (10, 0)
    assert (occupancy("Au", 5, 2), occupancy("Au", 6, 0)) == (10, 1)
    for number in range(1, 104):
        assert sum(o for _, _, o in ground_state_configuration(number)) == number


def test_form_factor_uses_the_exponents_of_the_whole_atom():
    """The Ti core [Ne]3s2 3p6 (18 electrons) in plain NumPy: normalised Slater
    orbitals r^n* exp(-zeta r) with the whole atom's exponents."""
    r = np.linspace(1e-6, 30.0, 300_001)  # Bohr
    zetas = {  # (n, occupancy): Z_eff / n*, from the hand-counted screening above
        (1, 2): (22 - 0.30) / 1.0,
        (2, 8): (22 - (7 * 0.35 + 2 * 0.85)) / 2.0,
        (3, 8): (22 - (7 * 0.35 + 8 * 0.85 + 2 * 1.00)) / 3.0,
    }
    G = np.array([0.0, 1.0, 4.0, 10.0])  # 1/Å
    expected = np.zeros_like(G)
    for (n, occupancy), zeta in zetas.items():
        u2 = (r ** _N_STAR[n] * np.exp(-zeta * r)) ** 2
        u2 /= np.trapezoid(u2, r)
        kr = np.outer(G / (1 / _BOHR), r)
        expected += occupancy * np.trapezoid(np.sinc(kr / np.pi) * u2, r, axis=-1)
    found = slater_core_form_factor("Ti", 18, G)
    np.testing.assert_allclose(found, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("symbol, core", [("Ti", 18), ("Sr", 28), ("Mo", 36)])
def test_far_from_the_core_its_potential_is_that_of_a_point_charge(symbol, core):
    """Shell theorem: beyond the core the potential is Nc / (4 pi eps0 r). The
    potential is evaluated from the form factor, smeared with a Gaussian of 0.5 Å
    (whose own far field is the point charge's), as (2 pi^2 eps0)^-1 int f(G) j0(Gr) dG."""
    G = np.linspace(0.0, 30.0, 60_001)
    sigma = 0.5
    f = slater_core_form_factor(symbol, core, G) * np.exp(-0.5 * (G * sigma) ** 2)
    for r in (4.0, 6.0):
        potential = np.trapezoid(f * np.sinc(G * r / np.pi), G) / (2 * np.pi**2 * eps0)
        assert potential == pytest.approx(core / (4 * np.pi * eps0 * r), rel=1e-3)
