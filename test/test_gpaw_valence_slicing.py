"""The planes of GPAW's valence potential must be integrated into the slices once.

Plane k is the sample at z = k dz and stands for the heights within dz / 2 of it,
so a slice takes each plane times the length of its heights inside the slice, and
the weights of every plane add up to dz over the slices of the cell.
"""

import sys
from fractions import Fraction

import numpy as np
import pytest
from ase import Atoms
from utils import rotated_by_hand

import abtem
from abtem.core.utils import safe_ceiling_int
from abtem.potentials.gpaw import integrate_slice
from abtem.potentials.iam import Potential

try:
    from gpaw import GPAW, PW

    from abtem.potentials.gpaw import GPAWPotential
except ImportError:
    pass

CELL = (3.2, 2.8, 3.6)
NZ = 36  # planes of the valence potential along z, spacing 0.1 A
SLICE_THICKNESSES = [
    0.1,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.6,
    0.7,
    0.8,
    0.9,
    1.0,
    1.2,
    1.7,
    3.6,
]


def _slice_limits(slice_thickness):
    """The slice limits and the depth GPAWPotential passes to integrate_slice, for
    the fewest equal slices no thicker than `slice_thickness`."""
    atoms = Atoms("C", positions=[(1.0, 1.0, 1.0)], cell=CELL, pbc=True)
    num_slices = max(safe_ceiling_int(CELL[2] / slice_thickness), 1)
    potential = Potential(atoms, sampling=0.5, num_slices=num_slices)
    return potential.get_sliced_atoms().slice_limits, potential.thickness


# The pure-numpy tests below loop over the slice thicknesses inside one test:
# each case takes milliseconds, so a test ID per thickness added only
# collection overhead. The thickness is named in every assertion message.


def test_the_weights_of_every_plane_add_up_to_its_spacing():
    gpts = (4, 3)
    for slice_thickness in SLICE_THICKNESSES + [0.05, 0.15]:
        limits, depth = _slice_limits(slice_thickness)
        # A potential that is 1 on plane k and 0 elsewhere: the slices must add
        # up to the plane's weight dz once.
        dz = depth / NZ
        for plane in range(NZ):
            array = np.zeros(gpts + (NZ,))
            array[..., plane] = 1.0
            total = sum(
                integrate_slice(array, gpts, a, b, depth).sum() / np.prod(gpts)
                for a, b in limits
            )
            assert total == pytest.approx(dz, rel=1e-12), (slice_thickness, plane)


def _plane_weights(start, stop):
    """
    The weights, in plane spacings, of the NZ planes in a slice from `start` to
    `stop` plane spacings, as exact fractions. Plane j stands for the heights from
    j - 1/2 to j + 1/2, and plane 0 also for those from NZ - 1/2 to NZ.
    """
    weights = []
    for j in range(NZ):
        cells = [(j - Fraction(1, 2), j + Fraction(1, 2))]
        if j == 0:
            cells.append((NZ - Fraction(1, 2), NZ + Fraction(1, 2)))
        weights.append(
            sum(max(Fraction(0), min(stop, hi) - max(start, lo)) for lo, hi in cells)
        )
    return weights


def test_each_plane_is_weighted_by_its_heights_in_the_slice():
    # n equal slices of nz planes: slice k runs from k * nz / n to (k + 1) * nz / n
    # plane spacings. The oracle uses no float slice limits. A plane has the value
    # j + 1, so the integral of a slice identifies which planes it holds and with
    # what weights, not only how many.
    gpts = (2, 2)
    array = np.ones(gpts + (NZ,)) * np.arange(1, NZ + 1)
    for slice_thickness in SLICE_THICKNESSES:
        limits, depth = _slice_limits(slice_thickness)
        n = len(limits)
        dz = depth / NZ
        for k, (a, b) in enumerate(limits):
            weights = _plane_weights(Fraction(k * NZ, n), Fraction((k + 1) * NZ, n))
            expected = dz * float(sum(w * (j + 1) for j, w in enumerate(weights)))
            result = integrate_slice(array, gpts, a, b, depth)
            assert result == pytest.approx(expected, abs=1e-12), (slice_thickness, k)


def test_slice_integrals_of_a_smooth_potential_are_centred_on_the_slices():
    # The planes of cos(q z + 0.3), one period over the depth, against its exact
    # integral through each slice. The error of the planes is of second order in
    # dz: the trapezoidal rule over the whole planes, (q dz)^2 / 12 of a slice, and
    # at most dz^2 / 8 times the largest slope at each limit inside a plane's
    # heights. Taking the planes from floor(a / dz) whole put each slice integral
    # dz / 2 below its slice, up to 0.14 off here (0.8 A), and gave slices thinner
    # than a plane either none or a whole plane.
    gpts = (2, 2)
    for slice_thickness in SLICE_THICKNESSES + [0.05, 0.15]:
        message = f"slice_thickness={slice_thickness}"
        limits, depth = _slice_limits(slice_thickness)
        dz = depth / NZ
        q = 2 * np.pi / depth
        z = np.arange(NZ) * dz
        array = np.ones(gpts + (1,)) * np.cos(q * z + 0.3)

        def antiderivative(z):
            return np.sin(q * z + 0.3) / q

        result = np.array(
            [integrate_slice(array, gpts, a, b, depth) for a, b in limits]
        )
        exact = np.array([antiderivative(b) - antiderivative(a) for a, b in limits])
        exact = exact[:, None, None] * np.ones(gpts)

        scale = np.abs(exact).max()
        atol = (q * dz) ** 2 / 12 * scale + 2 * dz**2 / 8 * q
        np.testing.assert_allclose(result, exact, rtol=0, atol=atol, err_msg=message)

        # With every limit on a plane the trapezoidal rule integrates the one
        # harmonic to (q dz / 2) cot(q dz / 2) of its integral, without a shift.
        planes = np.array(limits) / dz
        if np.allclose(planes, np.rint(planes), rtol=0, atol=1e-9):
            quadrature = (q * dz / 2) / np.tan(q * dz / 2)
            np.testing.assert_allclose(
                result, quadrature * exact, rtol=0, atol=1e-12, err_msg=message
            )


def test_slices_of_the_valence_potential_add_up_to_the_whole_cell():
    gpts = (8, 6)
    array = np.random.default_rng(0).normal(size=gpts + (NZ,))
    for slice_thickness in SLICE_THICKNESSES:
        limits, depth = _slice_limits(slice_thickness)
        slices = [integrate_slice(array, gpts, a, b, depth) for a, b in limits]

        assert all(np.isfinite(s).all() for s in slices), slice_thickness
        whole = array.sum(-1) * depth / NZ
        np.testing.assert_allclose(
            np.sum(slices, 0),
            whole,
            rtol=0,
            atol=1e-12 * np.abs(whole).max(),
            err_msg=f"slice_thickness={slice_thickness}",
        )


def test_a_slice_thinner_than_a_plane_gets_its_part_of_the_plane():
    # 0.05 A slices on 0.1 A planes: slice m lies within the heights of plane
    # (m + 1) // 2 (plane 0 for the last), and gets 0.05 A of it.
    limits, depth = _slice_limits(0.05)
    gpts = (8, 6)
    array = np.random.default_rng(1).normal(size=gpts + (NZ,))

    slices = [integrate_slice(array, gpts, a, b, depth) for a, b in limits]

    for m, s in enumerate(slices):
        np.testing.assert_allclose(
            s, 0.05 * array[..., ((m + 1) // 2) % NZ], rtol=0, atol=1e-12
        )
    whole = array.sum(-1) * depth / NZ
    np.testing.assert_allclose(
        np.sum(slices, 0), whole, rtol=0, atol=1e-12 * np.abs(whole).max()
    )


@pytest.mark.parametrize("limit", [0.25, 0.42, 1.0, 2.93])
def test_a_limit_splits_the_plane_whose_heights_it_lies_in(limit):
    # Plane j (from (j - 1/2) dz to (j + 1/2) dz) contains the limit when
    # j = floor(limit / dz + 1/2); the slices on either side share it by the
    # length of its heights on their side. A limit on a plane (1.0) halves it.
    gpts = (4, 3)
    dz = CELL[2] / NZ
    plane = int(np.floor(limit / dz + 0.5))
    array = np.zeros(gpts + (NZ,))
    array[..., plane] = 1.0
    before = integrate_slice(array, gpts, 0.0, limit, CELL[2])
    in_slice = integrate_slice(array, gpts, limit, limit + 0.5, CELL[2])
    np.testing.assert_allclose(before, limit - (plane - 0.5) * dz, rtol=0, atol=1e-12)
    np.testing.assert_allclose(in_slice, (plane + 0.5) * dz - limit, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "reps", [(1, 1, 1), (2, 3, 1), (3, 1, 2), (1, 2, 3), (2, 1, 5)]
)
@pytest.mark.parametrize("strided", [False, True])
def test_integrate_slice_of_one_period_equals_that_of_the_repeated_grid(reps, strided):
    # One period of 6 x 5 x 7 points, so the three axes differ, with a plane
    # spacing of 0.1 A along the last axis.
    array = np.random.default_rng(0).normal(size=(6, 5, 7))
    if strided:
        # As `_generate_slices` passes it for plane="yz": the planes lie along
        # the first axis of the calculator's grid.
        array = np.moveaxis(array, (1, 2), (0, 1))
    shape = array.shape
    dz = 0.1
    length = shape[2] * reps[2] * dz
    atoms = Atoms("C", positions=[(0.1, 0.1, 0.1)], cell=(1.0, 1.0, length), pbc=True)
    repeated = np.tile(array, reps)
    # The slice thickness only moves the limits, and whether gpts is a multiple
    # of the repeated grid only changes the Fourier crop after the planes are
    # summed; each case takes milliseconds, so they are looped over here.
    for slice_thickness in (0.1, 0.3, 0.4, 0.7, 1.1):
        potential = Potential(atoms, sampling=0.5, slice_thickness=slice_thickness)
        limits = list(potential.get_sliced_atoms().slice_limits)
        # Slices from 1.5 planes below to 1.5 planes above each face between two
        # periods take planes from both; the slice limits often land on the
        # faces.
        faces = [k * shape[2] * dz for k in range(1, reps[2])]
        limits += [(z - 1.5 * dz, z + 1.5 * dz) for z in faces]
        # A slice from inside the first period to inside the last holds the end
        # of a period, whole periods and the start of a period.
        limits.append((2.5 * dz, length - 1.5 * dz))
        for multiple in (True, False):
            gpts = (shape[0] * reps[0], shape[1] * reps[1])
            if not multiple:
                gpts = (gpts[0] + 3, gpts[1] - 1)
            for a, b in limits:
                expected = integrate_slice(repeated, gpts, a, b, potential.thickness)
                result = integrate_slice(array, gpts, a, b, potential.thickness, reps)
                np.testing.assert_allclose(
                    result,
                    expected,
                    rtol=0,
                    atol=1e-13 * np.abs(repeated).max(),
                    err_msg=f"{slice_thickness=}, {multiple=}, slice {a}:{b}",
                )


@pytest.fixture(scope="module")
def calculator():
    atoms = Atoms(
        "CO",
        positions=[(0.6, 0.8, 1.0), (1.9, 1.5, 2.4)],
        cell=CELL,
        pbc=True,
    )
    atoms.calc = GPAW(mode=PW(250), h=0.2, txt=None, symmetry="off")
    atoms.get_potential_energy()
    return atoms.calc


@pytest.fixture
def double_precision_numpy_fft():
    with abtem.config.set({"precision": "float64", "fft": "numpy"}):
        yield


needs_gpaw = pytest.mark.skipif("gpaw" not in sys.modules, reason="requires gpaw")


# The GPAW tests below build the one-slice (or one-cell) reference once and
# loop over the slicings compared with it: a test ID per slicing rebuilt the
# reference every time, and the module-scoped calculator fixture is solved
# again in every xdist worker that runs one of them.


@needs_gpaw
def test_gpaw_potential_slices_add_up_to_the_projection(
    calculator, double_precision_numpy_fft
):
    gpts = (32, 28)
    whole = GPAWPotential(calculator, gpts=gpts, slice_thickness=3.6).build(lazy=False)
    for slice_thickness in SLICE_THICKNESSES:
        sliced = GPAWPotential(
            calculator, gpts=gpts, slice_thickness=slice_thickness
        ).build(lazy=False)

        assert np.isfinite(sliced.array).all(), slice_thickness
        # The slices add up to the one-slice projection to the accuracy of the
        # per-atom core corrections (6.6e-7 of the maximum).
        error = np.abs(sliced.array.sum(0) - whole.array[0]).max()
        assert error < 1e-5 * np.abs(whole.array).max(), (slice_thickness, error)


@needs_gpaw
@pytest.mark.parametrize(
    "plane, gpts, length", [("xz", (32, 36), 2.8), ("yz", (28, 36), 3.2)]
)
def test_gpaw_potential_slices_add_up_to_the_projection_in_other_planes(
    calculator, double_precision_numpy_fft, plane, gpts, length
):
    whole = GPAWPotential(
        calculator, gpts=gpts, slice_thickness=length, plane=plane
    ).build(lazy=False)
    for slice_thickness in (0.1, 0.35, 0.4, 0.7, 0.8):
        sliced = GPAWPotential(
            calculator, gpts=gpts, slice_thickness=slice_thickness, plane=plane
        ).build(lazy=False)

        assert np.isfinite(sliced.array).all(), slice_thickness
        error = np.abs(sliced.array.sum(0) - whole.array[0]).max()
        assert error < 1e-5 * np.abs(whole.array).max(), (slice_thickness, error)


@needs_gpaw
@pytest.mark.parametrize("slice_thickness", [0.1, 0.3, 0.4, 0.6])
def test_repeated_gpaw_potential_in_thin_slices_is_the_one_cell_potential_tiled(
    calculator, double_precision_numpy_fft, slice_thickness
):
    gpts = (32, 28)
    unit = GPAWPotential(calculator, gpts=gpts, slice_thickness=slice_thickness).build(
        lazy=False
    )
    for reps in [(1, 1, 2), (2, 3, 2)]:
        repeated = GPAWPotential(
            calculator,
            gpts=(gpts[0] * reps[0], gpts[1] * reps[1]),
            slice_thickness=slice_thickness,
            repetitions=reps,
        ).build(lazy=False)

        tiled = np.tile(unit.array, (reps[2], reps[0], reps[1]))
        assert repeated.array.shape == tiled.shape, reps
        np.testing.assert_allclose(
            repeated.array,
            tiled,
            rtol=0,
            atol=1e-5 * np.abs(tiled).max(),
            err_msg=f"repetitions={reps}",
        )


def _converged_calculator(atoms):
    atoms = atoms.copy()
    atoms.calc = GPAW(
        mode=PW(250),
        h=0.2,
        txt=None,
        symmetry="off",
        convergence={"density": 1e-8, "eigenstates": 1e-12},
    )
    atoms.get_potential_energy()
    return atoms.calc


@needs_gpaw
@pytest.mark.slow
def test_gpaw_potential_in_plane_xz_is_that_of_the_calculation_rotated_by_hand(
    double_precision_numpy_fft,
):
    """Oracle independent of how the valence potential is moved: a second DFT
    calculation of the atoms rotated by hand to "xz", built in the xy plane, gives
    the same slices as the first built with plane="xz". The mirror image, whose
    axes are only permuted, differs from it within each slice."""
    atoms = Atoms(
        "CO", positions=[(0.6, 0.8, 1.0), (1.9, 1.5, 2.4)], cell=CELL, pbc=True
    )
    kwargs = dict(gpts=(32, 36), slice_thickness=0.7)

    in_plane = GPAWPotential(_converged_calculator(atoms), plane="xz", **kwargs).build(
        lazy=False
    )
    rotated = GPAWPotential(
        _converged_calculator(rotated_by_hand(atoms, "xz")), **kwargs
    ).build(lazy=False)

    assert in_plane.array.shape == rotated.array.shape
    scale = np.abs(rotated.array).max()
    np.testing.assert_allclose(in_plane.array, rotated.array, rtol=0, atol=1e-4 * scale)


@needs_gpaw
def test_thin_slices_of_gpaw_potential_do_not_follow_the_planes(calculator):
    # The valence potential of `calculator`, on planes DZ apart, in slices of DZ / 8.
    # As steps, the slices within the heights of one plane would all be equal.
    # The core corrections are subtracted with a valence potential of zero.
    from abtem.potentials.gpaw import _DummyGPAW

    dummy = _DummyGPAW.from_gpaw(calculator)
    nz = dummy.valence_potential.shape[2]
    kwargs = {"gpts": (16, 16), "slice_thickness": CELL[2] / nz / 8, "device": "cpu"}
    with abtem.config.set({"precision": "float64"}):
        full = GPAWPotential(dummy, **kwargs).build(lazy=False).array
        valence = dummy.valence_potential
        dummy.valence_potential = np.zeros_like(valence)
        core = GPAWPotential(dummy, **kwargs).build(lazy=False).array
    spectrum = np.abs(np.fft.rfft((core - full).mean((1, 2))))
    # A band-limited potential has nothing above the Nyquist frequency of its planes;
    # steps repeat its spectrum there.
    assert spectrum[nz // 2 + 1 :].max() < 1e-8 * spectrum.max()
    # The two slices that meet at a plane average to nearly its value.
    profile = (core - full).mean((1, 2)) / (CELL[2] / nz / 8)
    planes = valence.mean((0, 1))
    np.testing.assert_allclose(
        (profile[::8] + profile[7::8][np.arange(nz) - 1]) / 2,
        planes,
        rtol=0,
        atol=0.02 * np.abs(planes).max(),
    )


@needs_gpaw
def test_exchange_correlation_is_that_of_the_all_electron_density(
    calculator, double_precision_numpy_fft
):
    # GPAW's all-electron density on a grid of about 0.05 A, and its LDA potential,
    # are the reference for the difference between the potentials with and without
    # exchange and correlation. The lowest Fourier components in the plane, which the
    # grid of the reference resolves, are compared.
    from ase.units import Bohr, Hartree
    from gpaw.xc import XC

    density = calculator.get_all_electron_density(gridrefinement=4) * Bohr**3
    density = np.ascontiguousarray(density)[None]
    reference = np.zeros_like(density)
    XC("LDA").kernel.calculate(np.zeros_like(density[0]), density.copy(), reference)
    reference = -reference[0].mean(-1) * Hartree * CELL[2]

    kwargs = {"gpts": (64, 56), "slice_thickness": 0.6, "device": "cpu"}
    without = GPAWPotential(calculator, **kwargs)
    with_xc = GPAWPotential(calculator, exchange_correlation=True, **kwargs)
    result = (with_xc.build(lazy=False).array - without.build(lazy=False).array).sum(0)

    components = [np.fft.fft2(a)[:3, :3] / a.size for a in (result, reference)]
    assert components[1][0, 0].real > 1.0
    np.testing.assert_allclose(
        *components, rtol=0, atol=0.005 * np.abs(components[1]).max()
    )


@needs_gpaw
def test_exchange_correlation_reaches_the_tasks_of_an_ensemble(calculator):
    kwargs = {"gpts": (32, 28), "slice_thickness": 1.2, "device": "cpu"}
    frozen_phonons = abtem.FrozenPhonons(
        calculator.atoms, num_configs=2, sigmas=0.05, seed=1
    )
    potential = GPAWPotential(
        calculator, exchange_correlation=True, frozen_phonons=frozen_phonons, **kwargs
    )
    assert potential.copy().exchange_correlation
    lazy = potential.build(lazy=True).compute().array
    np.testing.assert_allclose(lazy, potential.build(lazy=False).array, rtol=1e-5)
    plain = GPAWPotential(calculator, frozen_phonons=frozen_phonons, **kwargs)
    # The exchange-correlation potential is attractive everywhere.
    assert (lazy.sum(1) > plain.build(lazy=False).array.sum(1)).all()
