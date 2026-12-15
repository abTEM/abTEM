"""Tests for the paraxial Pauli multislice solver (abtem.magnetism.multislice).

The analytic references follow Edström, Lubk & Rusz, PRB 94, 174414 (2016):
the spin of the beam precesses about a constant magnetic field at the rate
e*B/(hbar*k) per unit length [Eq. (21)], and a vortex beam with OAM l in the
vector potential A = B x r / 2 acquires phase at half that rate per quantum
of l — the g = 2 ratio of spin and orbital moments [Eq. (19)].
"""

import functools
import warnings

import numpy as np
import pytest
from ase.build import bulk
from utils import gpu

import abtem
from abtem.core.axes import SpinAxis
from abtem.core.energy import energy2wavelength
from abtem.finite_difference import DivergedError
from abtem.magnetism.iam import (
    MagneticField,
    MagneticFieldArray,
    VectorPotential,
    VectorPotentialArray,
)
from abtem.magnetism.multislice import e_over_hbar, pauli_multislice
from abtem.magnetism.utils import set_magnetic_moments
from abtem.multislice import (
    FourierMultislice,
    RealSpaceMultislice,
    multislice_and_detect,
)

# Every test here runs in double precision (the float64_precision fixture); the
# `float64` marker makes conftest.py skip their Metal/torch cases, which are
# single precision.
pytestmark = [
    pytest.mark.filterwarnings("ignore::numba.core.errors.NumbaPerformanceWarning"),
    pytest.mark.float64,
]

ENERGY = 100e3

# the two Pauli evolution schemes, keyed by short test-ID names
ALGORITHMS = {"series": RealSpaceMultislice(), "split": FourierMultislice()}


@pytest.fixture(autouse=True)
def float64_precision():
    previous = abtem.config.get("precision")
    abtem.config.set({"precision": "float64"})
    yield
    abtem.config.set({"precision": previous})


def to_numpy(array):
    if hasattr(array, "get"):
        return np.asarray(array.get())
    return np.asarray(array)


def zero_fields(n_slices, gpts, extent, slice_thickness):
    zeros = np.zeros((n_slices, 3, gpts, gpts))
    A = VectorPotentialArray(
        zeros.copy(), extent=(extent, extent), slice_thickness=slice_thickness
    )
    B = MagneticFieldArray(
        zeros.copy(), extent=(extent, extent), slice_thickness=slice_thickness
    )
    return A, B


def vacuum_potential(n_slices, gpts, extent, slice_thickness):
    return abtem.PotentialArray(
        np.zeros((n_slices, gpts, gpts)),
        slice_thickness=slice_thickness,
        extent=(extent, extent),
    )


def spin_expectation(array):
    up, down = array[0].ravel(), array[1].ravel()
    n = (np.abs(up) ** 2 + np.abs(down) ** 2).sum()
    sx = 2 * np.real(np.conj(up) @ down) / n
    sy = 2 * np.imag(np.conj(up) @ down) / n
    sz = ((np.abs(up) ** 2 - np.abs(down) ** 2).sum()) / n
    return np.array([sx, sy, sz])


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_to_spinor(device):
    probe = abtem.Probe(
        energy=ENERGY, semiangle_cutoff=20, gpts=64, extent=10, device=device
    )
    waves = probe.build(lazy=False)

    spinor = waves.to_spinor((1, 1j))

    assert spinor.shape == (2,) + waves.shape
    assert isinstance(spinor.ensemble_axes_metadata[0], SpinAxis)

    intensity = np.abs(to_numpy(spinor.array)) ** 2
    total = np.abs(to_numpy(waves.array)) ** 2
    assert np.allclose(intensity.sum(0), total, atol=1e-12)
    assert np.allclose(intensity[0], intensity[1])

    lazy = probe.build(lazy=True).to_spinor()
    assert lazy.array.chunks[0] == (2,)


def test_to_spinor_does_not_double_block_size():
    """build(scan=..., lazy=True) picks dask chunk sizes from max_batch="auto"
    before any spin axis exists. Pinning the new spin axis to a single chunk
    of 2 (needed since the solver mixes the two components) then doubles the
    byte size of every existing block unless the other ensemble axes are
    re-chunked to compensate -- a real source of GPU OOM inside
    pauli_multislice's per-slice FFTs, since the auto-chunking decision had
    no way to know spin was coming. to_spinor() must re-derive the ensemble
    chunking to land back near the pre-spinor block size, not silently
    inherit it unchanged."""
    from abtem.scan import GridScan

    probe = abtem.Probe(
        energy=ENERGY, semiangle_cutoff=20, gpts=256, extent=10, device="cpu"
    )
    scan = GridScan(start=(0, 0), end=(5, 5), gpts=(16, 16), endpoint=True)
    waves = probe.build(scan=scan, lazy=True, max_batch=4 * 256 * 256)

    pre_elements = np.prod(waves.array.chunksize)
    spinor = waves.to_spinor((1, 0))
    post_elements = np.prod(spinor.array.chunksize)

    assert spinor.array.chunks[0] == (2,)
    # allow some slack for indivisibility, but this must land close to 1x,
    # never anywhere near the unmitigated 2x
    assert post_elements <= 1.5 * pre_elements


def test_to_spinor_single_position_does_not_raise():
    """Edge case for the same fix: if the ensemble chunking is already at
    the minimum (one scan position per block, nothing left to shrink),
    to_spinor() must fall back to the smallest achievable chunking rather
    than raising (validate_chunks previously errored here, since the
    inferred budget became unsatisfiable once spin was pinned to 2)."""
    from abtem.scan import GridScan

    probe = abtem.Probe(
        energy=ENERGY, semiangle_cutoff=20, gpts=256, extent=10, device="cpu"
    )
    scan = GridScan(start=(0, 0), end=(5, 5), gpts=(1, 1), endpoint=True)
    waves = probe.build(scan=scan, lazy=True)

    spinor = waves.to_spinor((1, 0))
    assert spinor.array.chunks[0] == (2,)


def test_requires_spin_axis():
    gpts, extent, n, dz = 16, 10.0, 2, 1.0
    potential = vacuum_potential(n, gpts, extent, dz)
    A, B = zero_fields(n, gpts, extent, dz)
    waves = abtem.PlaneWave(energy=ENERGY, gpts=gpts, extent=extent).build(lazy=False)

    with pytest.raises(ValueError, match="to_spinor"):
        pauli_multislice(waves, potential, vector_potential=A, magnetic_field=B)


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("algorithm", ALGORITHMS.values(), ids=ALGORITHMS.keys())
def test_tilted_waves_raise(lazy, algorithm):
    """Tilt used to be dropped silently: the exit wave of a 20 mrad probe came
    out unshifted while the scalar multislice moved it by tan(tilt) * depth."""
    gpts, extent, n, dz = 16, 10.0, 2, 1.0
    potential = vacuum_potential(n, gpts, extent, dz)
    A, B = zero_fields(n, gpts, extent, dz)
    waves = abtem.PlaneWave(
        energy=ENERGY, gpts=gpts, extent=extent, tilt=(20.0, 0.0)
    ).build(lazy=lazy)

    with pytest.raises(NotImplementedError, match="tilted"):
        pauli_multislice(
            waves.to_spinor((1, 0)),
            potential,
            vector_potential=A,
            magnetic_field=B,
            algorithm=algorithm,
        )


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_scalar_limit(device):
    """With A = B = 0 each spinor channel must match the scalar real-space
    multislice."""
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    potential = abtem.Potential(
        atoms, gpts=64, slice_thickness=1.35, device=device
    ).build(lazy=False)

    probe = abtem.Probe(energy=ENERGY, semiangle_cutoff=25, device=device)
    probe.grid.match(potential)
    waves = probe.build(lazy=False)

    reference = multislice_and_detect(
        waves.copy(), potential, detectors=None, algorithm=RealSpaceMultislice()
    )[0]

    n = potential.num_slices
    A, B = zero_fields(
        n, potential.gpts[0], potential.extent[0], potential.slice_thickness
    )

    out = pauli_multislice(
        waves.copy().to_spinor((0.6, 0.8j)),
        potential,
        vector_potential=A,
        magnetic_field=B,
        algorithm=RealSpaceMultislice(),
    )

    reference_array = to_numpy(reference.array)
    out_array = to_numpy(out.array)
    scale = np.abs(reference_array).max()

    assert np.abs(out_array[0] - 0.6 * reference_array).max() / scale < 1e-12
    assert np.abs(out_array[1] - 0.8j * reference_array).max() / scale < 1e-12


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("method", ["series", "split"])
def test_constant_field_spin_precession(device, method):
    """Spin initially along z precesses about a constant B along x at the
    analytic rate e*B/(hbar*k). The split method's Zeeman factor is an exact
    per-pixel rotation, so it must reproduce this too."""
    gpts, extent = 32, 20.0
    n_slices, dz = 50, 10.0
    B0 = 2e4  # T; exaggerated to give an O(1 rad) rotation

    potential = vacuum_potential(n_slices, gpts, extent, dz)
    A, _ = zero_fields(n_slices, gpts, extent, dz)

    B_array = np.zeros((n_slices, 3, gpts, gpts))
    B_array[:, 0] = B0 * dz  # projected (slice-integrated) field
    B = MagneticFieldArray(B_array, slice_thickness=dz, extent=(extent, extent))

    waves = abtem.PlaneWave(energy=ENERGY, gpts=gpts, extent=extent, device=device)
    spinor = waves.build(lazy=False).to_spinor((1, 0))

    out = pauli_multislice(
        spinor, potential, vector_potential=A, magnetic_field=B,
        algorithm=ALGORITHMS[method],
    )

    wavelength = energy2wavelength(ENERGY)
    theta = e_over_hbar * B0 * wavelength / (2 * np.pi) * (n_slices * dz)
    expected = np.array([0.0, -np.sin(theta), np.cos(theta)])

    s = spin_expectation(to_numpy(out.array))
    assert np.allclose(s, expected, atol=1e-6)

    # a spin parallel to the field is stationary
    spinor = waves.build(lazy=False).to_spinor((1, 1))
    out = pauli_multislice(
        spinor, potential, vector_potential=A, magnetic_field=B,
        algorithm=ALGORITHMS[method],
    )
    s = spin_expectation(to_numpy(out.array))
    assert np.allclose(s, [1, 0, 0], atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_average_field_precession(device):
    """The uniform-field path's Zeeman contribution (average_field ->
    constant Zeeman, added to the local B regardless of direction)
    reproduces the analytic precession for a realistic field strength.

    This field is transverse (x), so it exercises the Zeeman path only --
    average_field's orbital (A_np) contribution is restricted to the axial
    component (see the `average_field` docstring), and a UserWarning is
    raised noting that a transverse component's orbital contribution is
    not applied."""
    gpts, extent = 32, 20.0
    n_slices, dz = 50, 10.0
    B0 = 2.0  # T, like the saturation field of Fe

    potential = vacuum_potential(n_slices, gpts, extent, dz)
    A, B = zero_fields(n_slices, gpts, extent, dz)

    spinor = (
        abtem.PlaneWave(energy=ENERGY, gpts=gpts, extent=extent, device=device)
        .build(lazy=False)
        .to_spinor((1, 0))
    )

    with pytest.warns(UserWarning, match="transverse"):
        out = pauli_multislice(
            spinor,
            potential,
            vector_potential=A,
            magnetic_field=B,
            average_field=(B0, 0, 0),
        )

    wavelength = energy2wavelength(ENERGY)
    theta = e_over_hbar * B0 * wavelength / (2 * np.pi) * (n_slices * dz)

    s = spin_expectation(to_numpy(out.array))
    assert abs(s[1] + theta) < 1e-7
    assert abs(s[2] - 1) < 1e-6

    # norm conservation (average_field's orbital contribution is dropped
    # for this transverse field, so there is no non-periodic A_np at all
    # here and no bandlimiting loss to accommodate; the loose tolerance is
    # kept only for consistency with the other precession tests)
    norm = (np.abs(to_numpy(out.array)) ** 2).sum() / (
        np.abs(to_numpy(spinor.array)) ** 2
    ).sum()
    assert abs(norm - 1) < 1e-4


def vortex_spinor(l, gpts, extent, device="cpu"):
    """Spin-up Gaussian vortex beam with OAM l, centred on the grid."""
    from abtem.core.backend import get_array_module

    x = (np.arange(gpts) - gpts / 2) * (extent / gpts)
    X, Y = np.meshgrid(x, x, indexing="ij")
    vortex = (X + 1j * np.sign(l) * Y) ** abs(l) * np.exp(
        -(X**2 + Y**2) / (2 * 6.0**2)
    )
    vortex /= np.sqrt((np.abs(vortex) ** 2).sum())

    waves = abtem.PlaneWave(
        energy=ENERGY, gpts=gpts, extent=extent, device=device
    ).build(lazy=False)
    xp = get_array_module(device)
    waves._array = xp.asarray(vortex.astype(to_numpy(waves.array).dtype))
    return waves.to_spinor((1, 0))


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("method", ["series", "split"])
def test_vortex_orbital_phase(device, method):
    """A vortex beam with OAM l in A = B x r / 2 acquires the orbital Zeeman
    phase -e*B*l/(2*hbar*k) per unit length, by both routes to that physics:

    - an explicitly supplied VectorPotentialArray (the A_xy.grad_xy term),
      checked separately for l = +L and l = -L;
    - `average_field`, where abTEM itself builds the non-periodic
      A_np = B x r / 2. That is the path the vortex OAM magnetic signal
      depends on, and `test_average_field_precession` (a plane wave) only
      probes its sigma.B Zeeman term, never the orbital one. Since
      `average_field` also contributes an l-independent Zeeman phase, it is
      checked through the l = +L minus l = -L difference, 2*phi.

    Each phase is measured against a field-free run of the same beam.
    """
    gpts, extent = 64, 40.0
    n_slices, dz = 10, 1.0
    B0 = 5e4  # T
    L = 2

    x = (np.arange(gpts) - gpts / 2) * (extent / gpts)
    X, Y = np.meshgrid(x, x, indexing="ij")

    potential = vacuum_potential(n_slices, gpts, extent, dz)
    A_zero, B_zero = zero_fields(n_slices, gpts, extent, dz)

    # the explicit-A route, A = B x r / 2 with B along z
    A_array = np.zeros((n_slices, 3, gpts, gpts))
    A_array[:, 0] = -0.5 * B0 * Y * dz
    A_array[:, 1] = +0.5 * B0 * X * dz
    A_explicit = VectorPotentialArray(
        A_array, slice_thickness=dz, extent=(extent, extent)
    )

    def run(spinor, **kwargs):
        out = pauli_multislice(
            spinor.copy(),
            potential,
            magnetic_field=B_zero,
            algorithm=ALGORITHMS[method],
            **kwargs,
        )
        return to_numpy(out.array[0])

    explicit, average = {}, {}
    for l in (L, -L):
        spinor = vortex_spinor(l, gpts, extent, device)
        reference = run(spinor, vector_potential=A_zero)
        explicit[l] = np.angle(
            np.vdot(reference, run(spinor, vector_potential=A_explicit))
        )
        average[l] = np.angle(
            np.vdot(
                reference,
                run(spinor, vector_potential=A_zero, average_field=(0.0, 0.0, B0)),
            )
        )

    wavelength = energy2wavelength(ENERGY)
    phase_per_l = -e_over_hbar * wavelength / (2 * np.pi) * B0 / 2 * (n_slices * dz)

    for l, phase in explicit.items():
        expected = phase_per_l * l
        assert abs(phase - expected) < 0.02 * abs(expected), (
            f"explicit A, l={l}: phase {phase}, expected {expected}"
        )

    avg = average[L] - average[-L]
    expected = 2 * phase_per_l * L
    # the average_field route reproduces the analytic orbital phase ...
    assert abs(avg - expected) < 0.05 * abs(expected)
    # ... and agrees with the explicitly-supplied-A route
    assert abs(avg - (explicit[L] - explicit[-L])) < 0.05 * abs(expected)


def test_average_field_transverse_warns_axial_is_silent():
    """A nonzero transverse (x or y) average_field component warns (see
    test_average_field_precession for why); a purely axial one does not
    warn at all -- checked here by relying on this project's
    filterwarnings=["error"], so an unexpected warning would itself raise
    and fail the test."""
    gpts, extent = 32, 20.0
    n_slices, dz = 5, 1.0
    potential = vacuum_potential(n_slices, gpts, extent, dz)
    A, B = zero_fields(n_slices, gpts, extent, dz)
    spinor = (
        abtem.PlaneWave(energy=ENERGY, gpts=gpts, extent=extent, device="cpu")
        .build(lazy=False)
        .to_spinor((1, 0))
    )

    for average_field in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 2.0)]:
        with pytest.warns(UserWarning, match="transverse"):
            pauli_multislice(
                spinor.copy(),
                potential,
                vector_potential=A,
                magnetic_field=B,
                average_field=average_field,
            )

    # purely axial: no warning at all (would raise under this project's
    # filterwarnings=["error"] if one fired)
    pauli_multislice(
        spinor.copy(),
        potential,
        vector_potential=A,
        magnetic_field=B,
        average_field=(0.0, 0.0, 2.0),
    )


def test_average_field_transverse_orbital_contribution_dropped():
    """average_field's ORBITAL contribution (A_np, driving A.grad orbital
    coupling) uses only the axial (z) component; a transverse (x, y)
    component must not alter it at all -- only its separate Zeeman
    (spin) effect applies (test_average_field_precession).

    Verified with the same construction as test_vortex_orbital_phase: the
    phase difference between l=+L and l=-L cancels the l-independent Zeeman
    contribution, isolating the orbital one. That difference must be
    identical whether or not a transverse component is present."""
    gpts, extent = 64, 40.0
    n_slices, dz = 10, 1.0
    Bz, Bx, L = 5e4, 3e4, 2

    potential = vacuum_potential(n_slices, gpts, extent, dz)
    A_zero, B_zero = zero_fields(n_slices, gpts, extent, dz)

    phases = {"axial": {}, "with_transverse": {}}
    for l in (L, -L):
        spinor = vortex_spinor(l, gpts, extent)
        reference = to_numpy(
            pauli_multislice(
                spinor.copy(), potential, vector_potential=A_zero,
                magnetic_field=B_zero,
            ).array[0]
        )
        for name, average_field in (
            ("axial", (0.0, 0.0, Bz)),
            ("with_transverse", (Bx, 0.0, Bz)),
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = pauli_multislice(
                    spinor.copy(),
                    potential,
                    vector_potential=A_zero,
                    magnetic_field=B_zero,
                    average_field=average_field,
                )
            phases[name][l] = np.angle(np.vdot(reference, to_numpy(out.array[0])))

    axial_only = phases["axial"][L] - phases["axial"][-L]
    with_transverse = phases["with_transverse"][L] - phases["with_transverse"][-L]

    assert abs(with_transverse - axial_only) < 1e-9


@pytest.mark.parametrize("method", ["series", "split"])
def test_large_vector_potential_diverges_loudly(method):
    """An explicit `vector_potential` large enough to push the per-slice
    A.grad Taylor series out of its radius of convergence must raise
    DivergedError rather than return a silently wrong result.

    Supplies the z-growing field explicitly (the shape a transverse
    average_field used to build internally, before
    test_average_field_transverse_rejected's restriction made that path
    unreachable), so this test exercises the divergence guard itself,
    independent of that restriction. `RealSpaceMultislice` already had
    this guard via `_multislice_exponential_series`'s shared growing-term/
    non-finite check; `FourierMultislice`'s own split-step A.grad series
    lacked the equivalent check and would instead return a
    finite-but-unphysical result for this exact configuration (verified
    directly: amplitude ~1e65, not even a NaN, so a naive `isfinite()`
    check downstream would not have caught it either)."""
    gpts, extent = 128, 40.0
    # The deepest slice carries the same order of A as slice 100 of a
    # B0 = 5e4 ramp, so the series leaves its radius of convergence within
    # these 10 slices instead of after ~50.
    n_slices, dz = 10, 10.0
    B0 = 1e6  # T-equivalent scale, deliberately unphysical to diverge fast

    potential = vacuum_potential(n_slices, gpts, extent, dz)
    A_array = np.zeros((n_slices, 3, gpts, gpts))
    z = (np.arange(n_slices) + 0.5) * dz
    A_array[:, 1] = -0.5 * B0 * z[:, None, None]
    A = VectorPotentialArray(A_array, slice_thickness=dz, extent=(extent, extent))
    _, B_zero = zero_fields(n_slices, gpts, extent, dz)

    spinor = vortex_spinor(2, gpts, extent)

    with pytest.raises(DivergedError):
        pauli_multislice(
            spinor,
            potential,
            vector_potential=A,
            magnetic_field=B_zero,
            algorithm=ALGORITHMS[method],
        )


def test_collinear_matches_adjusted_potential():
    """For a collinear sample (A along z only, no Zeeman) the Pauli solver
    must match the scalar path through adjust_coulomb_potential."""
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    dz = 1.35
    potential = abtem.Potential(atoms, gpts=64, slice_thickness=dz).build(lazy=False)
    n, gpts, extent = potential.num_slices, potential.gpts[0], potential.extent[0]

    rng = np.random.default_rng(7)
    A_array = np.zeros((n, 3, gpts, gpts))
    smooth = rng.standard_normal((n, 4, 4))
    from abtem.core.fft import fft_interpolate

    # use the potential's actual (depth-adjusted) slice thicknesses
    dzs = np.array(potential.slice_thickness)
    A_array[:, 2] = fft_interpolate(smooth, (n, gpts, gpts)) * 5.0 * dzs[:, None, None]
    A = VectorPotentialArray(
        A_array, extent=(extent, extent), slice_thickness=potential.slice_thickness
    )
    _, B = zero_fields(n, gpts, extent, potential.slice_thickness)

    probe = abtem.Probe(energy=ENERGY, semiangle_cutoff=25)
    probe.grid.match(potential)
    waves = probe.build(lazy=False)

    adjusted = A.adjust_coulomb_potential(potential, energy=ENERGY)
    reference = multislice_and_detect(
        waves.copy(), adjusted, detectors=None, algorithm=RealSpaceMultislice()
    )[0]

    out = pauli_multislice(
        waves.copy().to_spinor((1, 0)),
        potential,
        vector_potential=A,
        magnetic_field=B,
        algorithm=RealSpaceMultislice(),
    )

    reference_array = to_numpy(reference.array)
    out_array = to_numpy(out.array)
    scale = np.abs(reference_array).max()

    assert np.abs(out_array[0] - reference_array).max() / scale < 1e-10
    assert np.abs(out_array[1]).max() / scale < 1e-14


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_lazy_matches_eager(device):
    """The lazy dask path (spin axis pinned to one chunk) is identical to the
    eager path, including genuine spin mixing."""
    gpts, extent, n, dz = 32, 20.0, 10, 2.0

    rng = np.random.RandomState(0)
    potential = abtem.PotentialArray(
        rng.rand(n, gpts, gpts) * 10, slice_thickness=dz, extent=(extent, extent)
    )
    A = VectorPotentialArray(
        np.random.RandomState(1).randn(n, 3, gpts, gpts) * 0.5,
        slice_thickness=dz,
        extent=(extent, extent),
    )
    B = MagneticFieldArray(
        np.random.RandomState(2).randn(n, 3, gpts, gpts) * 5000,
        slice_thickness=dz,
        extent=(extent, extent),
    )

    pw = abtem.PlaneWave(energy=ENERGY, gpts=gpts, extent=extent, device=device)

    eager = pauli_multislice(
        pw.build(lazy=False).to_spinor((1, 0)),
        potential,
        vector_potential=A,
        magnetic_field=B,
    )
    lazy = pauli_multislice(
        pw.build(lazy=True).to_spinor((1, 0)),
        potential,
        vector_potential=A,
        magnetic_field=B,
    ).compute()

    assert np.abs(to_numpy(eager.array) - to_numpy(lazy.array)).max() < 1e-12
    # the off-diagonal Zeeman terms populated the spin-down channel
    assert np.abs(to_numpy(eager.array[1])).max() > 1e-4


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_vortex_probe_spinor(device):
    """A Probe with the built-in Vortex aperture composes with to_spinor and
    the Pauli solver: scanned batches work, the lazy path matches eager
    bit-exactly, and the beam equals the hand-built vortex construction
    (hard aperture disk times exp(il*phi) in reciprocal space)."""
    from abtem.scan import GridScan
    from abtem.transfer import Vortex

    gpts, extent, n, dz = 32, 20.0, 4, 2.0
    l = 2
    semiangle_cutoff = 25.0

    potential = abtem.PotentialArray(
        np.random.RandomState(0).rand(n, gpts, gpts) * 5,
        slice_thickness=dz,
        extent=(extent, extent),
    )
    A = VectorPotentialArray(
        np.random.RandomState(1).randn(n, 3, gpts, gpts) * 0.3,
        slice_thickness=dz,
        extent=(extent, extent),
    )
    B = MagneticFieldArray(
        np.random.RandomState(2).randn(n, 3, gpts, gpts) * 3000,
        slice_thickness=dz,
        extent=(extent, extent),
    )

    probe = abtem.Probe(
        aperture=Vortex(quantum_number=l, semiangle_cutoff=semiangle_cutoff),
        energy=ENERGY,
        extent=extent,
        gpts=gpts,
        device=device,
    )

    # the built-in Vortex equals the hand-built construction
    built = to_numpy(probe.build(lazy=False).array)
    base = to_numpy(
        abtem.Probe(
            semiangle_cutoff=semiangle_cutoff,
            energy=ENERGY,
            extent=extent,
            gpts=gpts,
            soft=False,
            device=device,
        )
        .build(lazy=False)
        .array
    )
    wavelength = energy2wavelength(ENERGY)
    k = np.fft.fftfreq(gpts, d=extent / gpts)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    mask = np.where(
        np.hypot(KX, KY) <= semiangle_cutoff * 1e-3 / wavelength,
        np.exp(1j * l * np.arctan2(KY, KX)),
        0.0,
    )
    mask[0, 0] = 0.0  # the vortex phase singularity carries no amplitude
    reference = np.fft.ifft2(np.fft.fft2(base) * mask)
    overlap = np.abs(np.vdot(built, reference)) / (
        np.linalg.norm(built) * np.linalg.norm(reference)
    )
    assert abs(overlap - 1) < 1e-12

    # the on-axis bin is zero, so +l and -l probes at mirrored positions are
    # exact mirror images -- required for mirror-difference magnetic signals
    assert np.abs(np.fft.fft2(to_numpy(built))[..., 0, 0]).max() < 1e-12
    p, Mp = (7.0, 11.0), (11.0, 7.0)
    bp = to_numpy(probe.build(scan=[list(p)], lazy=False).array)
    probe_m = abtem.Probe(
        aperture=Vortex(quantum_number=-l, semiangle_cutoff=semiangle_cutoff),
        energy=ENERGY,
        extent=extent,
        gpts=gpts,
        device=device,
    )
    bm = to_numpy(probe_m.build(scan=[list(Mp)], lazy=False).array)
    constant = np.vdot(bp.T, bm) / np.vdot(bp.T, bp.T)
    assert np.abs(bm - constant * bp.T).max() / np.abs(bm).max() < 1e-12

    # scanned spinor batch through the Pauli solver, lazy matches eager
    scan = GridScan(start=(5, 5), end=(10, 10), gpts=(2, 2), endpoint=False)
    eager = pauli_multislice(
        probe.build(scan=scan, lazy=False).to_spinor((1, 0)),
        potential,
        vector_potential=A,
        magnetic_field=B,
    )
    lazy = pauli_multislice(
        probe.build(scan=scan, lazy=True).to_spinor((1, 0)),
        potential,
        vector_potential=A,
        magnetic_field=B,
    ).compute()

    assert eager.shape == (2, 2, 2, gpts, gpts)
    assert np.abs(to_numpy(eager.array) - to_numpy(lazy.array)).max() < 1e-12
    # the off-diagonal Zeeman terms populated the spin-down channel
    assert np.abs(to_numpy(eager.array)[1]).max() > 0


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_average_field_zeeman_without_periodic_field(device):
    """average_field applies its constant Zeeman term also when no periodic
    magnetic_field is given (only the periodic Zeeman part is omitted).

    This field is also transverse, so it additionally raises the
    "orbital contribution not applied" warning from
    test_average_field_precession; both are expected here."""
    gpts, extent = 32, 20.0
    n_slices, dz = 50, 10.0
    B0 = 2.0  # T

    potential = vacuum_potential(n_slices, gpts, extent, dz)
    A, _ = zero_fields(n_slices, gpts, extent, dz)

    spinor = (
        abtem.PlaneWave(energy=ENERGY, gpts=gpts, extent=extent, device=device)
        .build(lazy=False)
        .to_spinor((1, 0))
    )

    # Not pytest.warns(match=...): this call raises two different warnings
    # (missing magnetic_field, and average_field's transverse component --
    # see test_average_field_precession), and pytest.warns' matching did
    # not reliably coexist with the second, unrelated one here. Verified
    # directly instead, the same way: record everything, then check.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = pauli_multislice(
            spinor, potential, vector_potential=A, average_field=(B0, 0, 0)
        )
    assert any("magnetic_field" in str(w.message) for w in caught)

    wavelength = energy2wavelength(ENERGY)
    theta = e_over_hbar * B0 * wavelength / (2 * np.pi) * (n_slices * dz)

    s = spin_expectation(to_numpy(out.array))
    assert abs(s[1] + theta) < 1e-7


def test_fields_bundle_defaults():
    """pauli_multislice(fields=...) picks up the potential, both field
    arrays and average_field from the bundle, matching the explicit call;
    an explicit zero average_field suppresses the bundle's uniform field.

    average_field here is transverse, so both calls also raise the
    "orbital contribution not applied" warning from
    test_average_field_precession."""
    from abtem.magnetism.gpaw import GPAWMagneticFields

    gpts, extent, n, dz = 32, 20.0, 10, 2.0
    potential = abtem.PotentialArray(
        np.random.RandomState(0).rand(n, gpts, gpts) * 10,
        slice_thickness=dz,
        extent=(extent, extent),
    )
    A = VectorPotentialArray(
        np.random.RandomState(1).randn(n, 3, gpts, gpts) * 0.5,
        slice_thickness=dz,
        extent=(extent, extent),
    )
    B = MagneticFieldArray(
        np.random.RandomState(2).randn(n, 3, gpts, gpts) * 5000,
        slice_thickness=dz,
        extent=(extent, extent),
    )
    average_field = np.array([2.0, 1.0, 0.5])

    fields = GPAWMagneticFields(
        potential=potential,
        vector_potential=A,
        magnetic_field=B,
        average_field=average_field,
    )

    spinor = (
        abtem.PlaneWave(energy=ENERGY, gpts=gpts, extent=extent)
        .build(lazy=False)
        .to_spinor((1, 0))
    )

    with pytest.warns(UserWarning, match="transverse"):
        out_bundle = pauli_multislice(spinor.copy(), fields=fields)
        out_explicit = pauli_multislice(
            spinor.copy(),
            potential,
            vector_potential=A,
            magnetic_field=B,
            average_field=average_field,
        )
    assert np.array_equal(to_numpy(out_bundle.array), to_numpy(out_explicit.array))

    out_zero = pauli_multislice(spinor.copy(), fields=fields, average_field=(0, 0, 0))
    out_none = pauli_multislice(
        spinor.copy(), potential, vector_potential=A, magnetic_field=B
    )
    assert np.array_equal(to_numpy(out_zero.array), to_numpy(out_none.array))


def test_constant_magnetic_field_of_a_slab():
    """Inside a slab the demagnetizing field cancels the normal part of
    mu_0 * M and leaves the tangential part."""
    from abtem.magnetism.gpaw import calculate_constant_magnetic_field

    rng = np.random.default_rng(5)
    magnetization = rng.standard_normal((3, 4, 5, 6)) + np.array([1.0, -2.0, 3.0])[
        :, None, None, None
    ]
    periodic = calculate_constant_magnetic_field(magnetization)
    normal = np.array([1.0, 2.0, 2.0]) / 3.0
    slab = calculate_constant_magnetic_field(magnetization, slab_normal=2 * normal)

    assert abs(slab @ normal) < 1e-12 * np.abs(periodic).max()
    assert np.allclose(slab, periodic - normal * (periodic @ normal))
    assert np.allclose(
        calculate_constant_magnetic_field(magnetization, slab_normal=(0, 0, 1)),
        [periodic[0], periodic[1], 0.0],
    )


def test_split_series_zero_wave_and_term_limit():
    """The split-step A.grad series returns a zero wave unchanged (its
    convergence ratio used to be 0 / 0) and raises when it runs out of terms
    instead of returning an unconverged wave."""
    from abtem.finite_difference import NotConvergedError
    from abtem.magnetism.multislice import _pauli_multislice_step_split
    from abtem.magnetism.pauli import ADotGradientOperator

    gpts, extent, n, dz = 16, 10.0, 2, 1.0
    potential = vacuum_potential(n, gpts, extent, dz)
    A_array = np.random.default_rng(3).standard_normal((n, 3, gpts, gpts)) * 50.0
    A = VectorPotentialArray(A_array, slice_thickness=dz, extent=(extent, extent))
    B = MagneticFieldArray(
        np.zeros((n, 3, gpts, gpts)), slice_thickness=dz, extent=(extent, extent)
    )
    waves = abtem.PlaneWave(energy=ENERGY, gpts=gpts, extent=extent).build(lazy=False)

    zero = waves.to_spinor((1, 0))
    zero._array = zero._array * 0
    out = pauli_multislice(
        zero, potential, vector_potential=A, magnetic_field=B,
        algorithm=FourierMultislice(),
    )
    assert np.all(to_numpy(out.array) == 0)

    potential_slice = next(potential.generate_slices())
    with pytest.raises(NotConvergedError):
        _pauli_multislice_step_split(
            waves.to_spinor((1, 0)),
            potential_slice,
            A_array[0] / dz,
            None,
            a_dot_gradient=ADotGradientOperator(6),
            spin_axis=0,
            max_terms=2,
        )


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("accuracy", [2, 6])
def test_a_dot_gradient_kernels_match_reference(device, accuracy):
    """The fused A.grad stencil (wrap-around indexing, no padding) and its
    series term, which adds itself to an accumulator and sums its absolute
    values in the same pass, against np.roll finite differences."""
    from abtem.magnetism.pauli import (
        _a_dot_gradient_stencil,
        first_derivative_fd_coefficients,
    )

    xp = np if device == "cpu" else __import__("cupy")
    rng = np.random.default_rng(4)
    M, H, W, sampling = 3, 9, 11, (0.1, 0.12)

    def c(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    a, accumulator, Ax, Ay = c(M, H, W), c(M, H, W), c(H, W), c(H, W)
    Ax_u, Ay_u = c(M, W), c(M, H)
    coefficients = np.array(first_derivative_fd_coefficients[accuracy])
    n = len(coefficients) // 2
    reference = sum(
        coefficients[k + n] / sampling[0] * np.roll(a, -k, axis=1)
        for k in range(-n, n + 1)
    ) * (Ax + Ax_u[:, None, :]) + sum(
        coefficients[k + n] / sampling[1] * np.roll(a, -k, axis=2)
        for k in range(-n, n + 1)
    ) * (Ay + Ay_u[:, :, None])

    stencil = _a_dot_gradient_stencil(accuracy, sampling, np.complex128, device)
    d = [xp.asarray(x) for x in (a, Ax, Ay, Ax_u, Ay_u)]
    assert np.allclose(to_numpy(stencil(*d)), reference, rtol=1e-12, atol=1e-12)

    scale = 0.3 - 0.2j
    accumulated = xp.asarray(accumulator.copy())
    term, amplitude = stencil.series_term(*d, scale, accumulator=accumulated)
    assert np.allclose(to_numpy(term), scale * reference, rtol=1e-12, atol=1e-12)
    assert np.allclose(to_numpy(accumulated), accumulator + scale * reference)
    assert np.isclose(amplitude, np.abs(scale * reference).sum(), rtol=1e-12)


@pytest.mark.parametrize("device", [gpu])
def test_a_dot_gradient_stencil_first_use_from_many_threads(device):
    """The stencil is cached and shared by the threads of a lazy computation,
    so its first use may come from several at once (one thread used to find the
    coefficients another had only half made: KeyError). A race, so many fresh
    stencils are each used for the first time by many threads."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    import cupy as cp

    from abtem.magnetism.pauli import _a_dot_gradient_stencil

    rng = np.random.default_rng(8)
    M, H, W = 2, 16, 18
    a = rng.standard_normal((M, H, W)) + 1j * rng.standard_normal((M, H, W))
    Ax, Ay = (rng.standard_normal((H, W)) + 0j for _ in range(2))
    d = [cp.asarray(x) for x in (a, Ax, Ay)]
    threads, trials = 16, 40

    with ThreadPoolExecutor(threads) as pool:
        for trial in range(trials):
            # a sampling no other call uses, so that the stencil is built here
            stencil = _a_dot_gradient_stencil(
                6, (0.1 + 1e-4 * trial, 0.2 + 1e-4 * trial), np.complex128, device
            )
            barrier = Barrier(threads)

            def first_use(_):
                barrier.wait()
                term, amplitude = stencil.series_term(*d, None, None, 0.5)
                return to_numpy(term), amplitude

            results = list(pool.map(first_use, range(threads)))
            for term, amplitude in results[1:]:
                assert np.array_equal(term, results[0][0])
                assert amplitude == results[0][1]


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("spin_axis", [0, 1, 2])
def test_spin_rotation_matches_reference(device, spin_axis):
    """The one-pass spin rotation and transmission, for any position of the
    spin axis among the ensemble axes, and the amplitude it returns."""
    from abtem.magnetism.pauli import spin_rotation

    xp = np if device == "cpu" else __import__("cupy")
    rng = np.random.default_rng(5)
    shape = [3, 4, 4, 7, 8]
    shape[spin_axis] = 2

    def c(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    waves = c(*shape)
    t, u, u_up_down, u_down_up = (c(7, 8) for _ in range(4))
    up = np.take(waves, 0, axis=spin_axis)
    down = np.take(waves, 1, axis=spin_axis)
    expected = np.stack(
        [(u * up + u_up_down * down) * t, (np.conj(u) * down + u_down_up * up) * t],
        axis=spin_axis,
    )

    rotated = xp.asarray(waves)
    amplitude = spin_rotation(
        rotated, spin_axis, *(xp.asarray(x) for x in (t, u, u_up_down, u_down_up))
    )
    assert np.allclose(to_numpy(rotated), expected, rtol=1e-12, atol=1e-12)
    assert np.isclose(amplitude, np.abs(expected).sum(), rtol=1e-12)


def test_default_algorithm_is_fourier():
    """The default scheme is FourierMultislice(), as for Waves.multislice."""
    gpts, extent, n, dz = 32, 10.0, 4, 1.0
    rng = np.random.default_rng(6)
    potential = abtem.PotentialArray(
        rng.random((n, gpts, gpts)), slice_thickness=dz, extent=(extent, extent)
    )
    A = VectorPotentialArray(
        rng.standard_normal((n, 3, gpts, gpts)), slice_thickness=dz,
        extent=(extent, extent),
    )
    B = MagneticFieldArray(
        rng.standard_normal((n, 3, gpts, gpts)) * 100, slice_thickness=dz,
        extent=(extent, extent),
    )
    probe = abtem.Probe(energy=ENERGY, semiangle_cutoff=20, gpts=gpts, extent=extent)
    spinor = probe.build(lazy=False).to_spinor((1, 0))

    def run(**kwargs):
        out = pauli_multislice(
            spinor.copy(), potential, vector_potential=A, magnetic_field=B, **kwargs
        )
        return to_numpy(out.array)

    assert np.array_equal(run(), run(algorithm=FourierMultislice()))
    assert not np.allclose(run(), run(algorithm=RealSpaceMultislice()))


def test_mismatched_slice_thickness_raises():
    """Equal slice counts but different slice thicknesses would silently
    mis-scale the field rates, so they must be rejected."""
    gpts, extent, n = 16, 10.0, 4
    potential = vacuum_potential(n, gpts, extent, 1.0)
    A, B = zero_fields(n, gpts, extent, 2.0)

    spinor = (
        abtem.PlaneWave(energy=ENERGY, gpts=gpts, extent=extent)
        .build(lazy=False)
        .to_spinor((1, 0))
    )

    with pytest.raises(ValueError, match="slice thickness"):
        pauli_multislice(spinor, potential, vector_potential=A, magnetic_field=B)


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_rectangular_grid(device):
    """Spin precession on a rectangular grid with unequal samplings,
    exercising the non-square handling of the stencils, fields and extent."""
    gpts, extent = (24, 40), (12.0, 30.0)
    n_slices, dz = 20, 10.0
    B0 = 2e4

    potential = abtem.PotentialArray(
        np.zeros((n_slices,) + gpts), slice_thickness=dz, extent=extent
    )
    A = VectorPotentialArray(
        np.zeros((n_slices, 3) + gpts), slice_thickness=dz, extent=extent
    )
    B_array = np.zeros((n_slices, 3) + gpts)
    B_array[:, 0] = B0 * dz
    B = MagneticFieldArray(B_array, slice_thickness=dz, extent=extent)

    spinor = (
        abtem.PlaneWave(energy=ENERGY, gpts=gpts, extent=extent, device=device)
        .build(lazy=False)
        .to_spinor((1, 0))
    )
    out = pauli_multislice(spinor, potential, vector_potential=A, magnetic_field=B)

    wavelength = energy2wavelength(ENERGY)
    theta = e_over_hbar * B0 * wavelength / (2 * np.pi) * (n_slices * dz)
    s = spin_expectation(to_numpy(out.array))
    assert np.allclose(s, [0.0, -np.sin(theta), np.cos(theta)], atol=1e-6)


def test_auto_rotation_recorded():
    """The rotation that rotate_field applies to the magnetization is
    recorded on the builder, so gpaw_magnetic_fields can transform the
    separately computed average_field consistently."""
    from abtem.magnetism.gpaw import (
        _ROTATION_Y_INTO_Z,
        MagnetizationVectorPotential,
    )

    n = 16
    cell = np.diag([8.0, 8.0, 8.0])
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    # collinear spin density varying along x: A = curl solve gives A_y only,
    # so the auto rotation must pick the y-into-z swap
    spin_density = np.broadcast_to(
        (1.0 + 0.5 * np.cos(x))[:, None, None], (n, n, n)
    ).copy()

    builder = MagnetizationVectorPotential(
        spin_density, cell, gpts=n, slice_thickness=0.5, rotate_field="auto"
    )
    built = builder.build()

    assert builder._resolved_rotation_matrix is not None
    assert np.allclose(builder._resolved_rotation_matrix, _ROTATION_Y_INTO_Z)

    # the built A indeed carries its magnetic component along z
    array = np.asarray(built.array)
    assert np.abs(array[:, 2]).max() > 10 * np.abs(array[:, :2]).max()

    # without rotation nothing is recorded
    builder_none = MagnetizationVectorPotential(
        spin_density, cell, gpts=n, slice_thickness=0.5, rotate_field=None
    )
    builder_none.build()
    assert builder_none._resolved_rotation_matrix is None


def _smooth_random_density(shape, seed):
    # band-limited, varying along every axis, so that no field component
    # vanishes by symmetry
    rng = np.random.default_rng(seed)
    density = rng.standard_normal(shape)
    for axis, n in enumerate(shape):
        k = np.fft.fftfreq(n)[(slice(None),) + (None,) * (len(shape) - 1 - axis)]
        density = np.real(
            np.fft.ifft(np.fft.fft(density, axis=axis) * (np.abs(k) < 0.2), axis=axis)
        )
    return density


@pytest.mark.parametrize("quantity", ["vector_potential", "magnetic_field"])
def test_rotate_field_turns_the_magnetization(quantity):
    """A rotated collinear field is the field of the turned magnetization.
    Turning only the components of the built A and B left A_z right but got
    A_x, A_y and every component of B wrong (B_z by 70%, with flipped sign)."""
    from abtem.magnetism.gpaw import (
        MagnetizationMagneticField,
        MagnetizationVectorPotential,
    )

    builder_cls = {
        "vector_potential": MagnetizationVectorPotential,
        "magnetic_field": MagnetizationMagneticField,
    }[quantity]

    shape = (12, 14, 16)
    cell = np.diag([6.0, 7.0, 8.0])
    density = _smooth_random_density(shape, seed=3)
    kwargs = dict(gpts=shape[:2], slice_thickness=1.0)

    auto = builder_cls(density, cell, rotate_field="auto", **kwargs)
    rotated = np.asarray(auto.build().array)

    direction = auto._resolved_rotation_matrix @ np.array([0.0, 0.0, 1.0])
    assert abs(direction[2]) < 1e-12
    magnetization = direction[:, None, None, None] * density
    direct = np.asarray(
        builder_cls(magnetization, cell, rotate_field=None, **kwargs).build().array
    )

    assert np.abs(direct).max() > 0
    assert np.allclose(rotated, direct, rtol=0, atol=1e-12 * np.abs(direct).max())


@pytest.mark.parametrize("plane", ["xy", "yz", "zx"])
def test_rotated_field_is_the_curl_of_the_rotated_vector_potential(plane):
    """B_z = d_x A_y - d_y A_x holds slice by slice for the projected fields,
    for any rotation and plane, only if both are fields of one magnetization."""
    from abtem.magnetism.gpaw import (
        MagnetizationMagneticField,
        MagnetizationVectorPotential,
    )

    shape = (12, 14, 16)
    cell = np.diag([6.0, 7.0, 8.0])
    magnetization = np.stack(
        [_smooth_random_density(shape, seed) for seed in (0, 1, 2)]
    )
    kwargs = dict(
        rotate_field=(0.3, 0.5, 0.7), plane=plane, sampling=0.5, slice_thickness=1.0
    )

    A = MagnetizationVectorPotential(magnetization, cell, **kwargs).build()
    B = MagnetizationMagneticField(magnetization, cell, **kwargs).build()
    A_array, B_array = np.asarray(A.array), np.asarray(B.array)

    nx, ny = A_array.shape[-2:]
    kx = 2j * np.pi * np.fft.fftfreq(nx, A.sampling[0])[:, None]
    ky = 2j * np.pi * np.fft.fftfreq(ny, A.sampling[1])[None]
    A_hat = np.fft.fft2(A_array)
    curl_z = np.real(np.fft.ifft2(kx * A_hat[:, 1] - ky * A_hat[:, 0]))

    assert np.abs(B_array[:, 2]).max() > 0
    assert np.allclose(
        curl_z, B_array[:, 2], rtol=0, atol=1e-9 * np.abs(B_array[:, 2]).max()
    )


def test_iam_noncollinear_smoke():
    """End-to-end run with quasi-dipole IAM fields from canted atomic
    moments: finite result, near-unit norm, and a magnetic signal that
    vanishes when the moments are removed."""
    # (2, 2, 1) on 32^2 shows the same as (2, 2, 2) on 64^2: norm loss 0.9%
    # vs 0.8% (limit 5%), magnetic difference 5e-7 vs 2e-7 (limit 1e-8)
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True) * (2, 2, 1)
    moments = np.zeros((len(atoms), 3))
    moments[:, 0] = 2.2 * np.sign(np.cos(np.arange(len(atoms))))  # canted/alternating
    moments[:, 2] = 2.2
    set_magnetic_moments(atoms, moments)

    gpts, dz = 32, 0.5
    potential = abtem.Potential(atoms, gpts=gpts, slice_thickness=dz).build(
        lazy=False
    )

    A = VectorPotential(atoms, gpts=gpts, slice_thickness=dz).build(lazy=False)
    B = MagneticField(atoms, gpts=gpts, slice_thickness=dz).build(lazy=False)

    assert A.num_slices == potential.num_slices

    # genuinely non-collinear fields: all three components populated
    assert all(np.abs(np.asarray(B.array)[:, i]).max() > 0 for i in range(3))

    probe = abtem.Probe(energy=ENERGY, semiangle_cutoff=25)
    probe.grid.match(potential)
    spinor = probe.build(lazy=False).to_spinor((1, 0))

    out = pauli_multislice(
        spinor.copy(), potential, vector_potential=A, magnetic_field=B
    )
    out_array = to_numpy(out.array)

    assert np.all(np.isfinite(out_array))
    # a percent-level intensity loss is expected: the antialias bandlimit
    # clips high-angle scattering from the strongly scattering Fe crystal
    norm = (np.abs(out_array) ** 2).sum() / (np.abs(to_numpy(spinor.array)) ** 2).sum()
    assert abs(norm - 1) < 0.05

    # removing the moments removes the magnetic signal
    A_zero, B_zero = zero_fields(
        potential.num_slices, gpts, potential.extent[0], potential.slice_thickness
    )
    out_zero = pauli_multislice(
        spinor.copy(), potential, vector_potential=A_zero, magnetic_field=B_zero
    )
    difference = np.abs(out_array - to_numpy(out_zero.array)).max()
    assert difference > 1e-8

    assert np.abs(to_numpy(out_zero.array)[1]).max() == 0
    assert np.abs(out_array[1]).max() > 0


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_split_matches_series(device):
    """The split-step method agrees with the per-slice-exact series method
    up to the expected Strang splitting error, which shrinks with slice
    thickness."""
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True) * (2, 2, 1)
    set_magnetic_moments(atoms, np.tile([0.0, 0.0, 2.2], (len(atoms), 1)))

    # 0.18 Angstrom sampling: coarse error 0.009 (vs 0.024 at 64 gpts),
    # Cauchy ratio e2/e1 0.49 (vs 0.45)
    gpts = 32

    @functools.cache
    def fields(dz):
        potential = abtem.Potential(
            atoms, gpts=gpts, slice_thickness=dz, device=device
        ).build(lazy=False)
        A = VectorPotential(
            atoms, gpts=gpts, slice_thickness=dz, device=device
        ).build(lazy=False)
        B = MagneticField(atoms, gpts=gpts, slice_thickness=dz, device=device).build(
            lazy=False
        )
        return potential, A, B

    @functools.cache
    def run(method, dz):
        potential, A, B = fields(dz)
        probe = abtem.Probe(energy=ENERGY, semiangle_cutoff=25, device=device)
        probe.grid.match(potential)
        spinor = probe.build(lazy=False).to_spinor((1, 0))
        out = pauli_multislice(
            spinor,
            potential,
            vector_potential=A,
            magnetic_field=B,
            average_field=(0, 0, 2.2),
            algorithm=ALGORITHMS[method],
        )
        return to_numpy(out.array)

    # sanity: at coarse slicing the two methods agree at the few-percent
    # level (the residual mixes split's Strang error with the series
    # method's dz-independent finite-difference dispersion, so an exact
    # convergence rate against the series is not testable here)
    dz_coarse = 2.87 / 2
    err_coarse = np.abs(run("split", dz_coarse) - run("series", dz_coarse)).max()
    scale = np.abs(run("series", dz_coarse)).max()
    assert err_coarse / scale < 0.05

    # Cauchy self-convergence of the split method with slice thickness
    e1 = np.abs(run("split", 2.87 / 2) - run("split", 2.87 / 4)).max()
    e2 = np.abs(run("split", 2.87 / 4) - run("split", 2.87 / 8)).max()
    assert e2 < e1


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_split_exit_planes(device):
    """The split method's Strang bookkeeping (trailing half-propagation
    completed on a copy at exit planes) gives exit waves identical to
    independent runs truncated at the same thickness."""
    gpts, extent, dz = 32, 20.0, 2.0
    n = 6
    rng = np.random.default_rng(11)

    V = rng.random((n, gpts, gpts)) * 30.0
    A_array = rng.standard_normal((n, 3, gpts, gpts)) * 0.5
    B_array = rng.standard_normal((n, 3, gpts, gpts)) * 100.0

    probe = abtem.Probe(
        energy=ENERGY, semiangle_cutoff=20, gpts=gpts, extent=extent, device=device
    )
    spinor_input = probe.build(lazy=False).to_spinor((0.8, 0.6j))

    full = abtem.PotentialArray(
        V, slice_thickness=dz, extent=(extent, extent), exit_planes=2
    )
    A = VectorPotentialArray(
        A_array, slice_thickness=dz, extent=(extent, extent)
    )
    B = MagneticFieldArray(B_array, slice_thickness=dz, extent=(extent, extent))

    out = pauli_multislice(
        spinor_input.copy(),
        full,
        vector_potential=A,
        magnetic_field=B,
        algorithm=FourierMultislice(),
    )
    out_array = to_numpy(out.array)

    # exit_planes=2 includes the entrance plane (-1) at index 0
    assert to_numpy(out.array).shape[0] == 4
    for i, k in enumerate((2, 4, 6), start=1):
        truncated = abtem.PotentialArray(
            V[:k], slice_thickness=dz, extent=(extent, extent)
        )
        A_k = VectorPotentialArray(
            A_array[:k], slice_thickness=dz, extent=(extent, extent)
        )
        B_k = MagneticFieldArray(
            B_array[:k], slice_thickness=dz, extent=(extent, extent)
        )
        reference = pauli_multislice(
            spinor_input.copy(),
            truncated,
            vector_potential=A_k,
            magnetic_field=B_k,
            algorithm=FourierMultislice(),
        )
        assert (
            np.abs(out_array[i] - to_numpy(reference.array)).max() < 1e-12
        ), f"exit plane at {k} slices does not match an independent run"


def test_z_periodic_fields():
    """Fields covering one z-period of a repeating potential are cycled
    modulo their slice count, matching explicitly z-tiled fields; also a
    CrystalPotential smoke test for the same workflow.

    Run with the split scheme only: the modulo slice lookup and the
    divisibility check happen before the series/split dispatch, and the
    series scheme took 7x longer here."""
    from abtem.potentials.iam import CrystalPotential

    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    set_magnetic_moments(atoms, np.tile([0.0, 0.0, 2.2], (len(atoms), 1)))

    gpts_cell, xy_reps, z_reps = 16, 3, 4
    dz = 2.87 / 2
    gpts = gpts_cell * xy_reps

    A_unit = VectorPotential(atoms, gpts=gpts_cell, slice_thickness=dz).build(
        lazy=False
    ).tile((xy_reps, xy_reps, 1))
    B_unit = MagneticField(atoms, gpts=gpts_cell, slice_thickness=dz).build(
        lazy=False
    ).tile((xy_reps, xy_reps, 1))
    A_tiled = A_unit.tile((1, 1, z_reps))
    B_tiled = B_unit.tile((1, 1, z_reps))

    unit_potential = abtem.Potential(
        atoms * (xy_reps, xy_reps, 1), gpts=gpts, slice_thickness=dz
    ).build(lazy=False)
    crystal = CrystalPotential(unit_potential, (1, 1, z_reps))

    probe = abtem.Probe(
        energy=ENERGY, semiangle_cutoff=25, gpts=gpts, extent=2.87 * xy_reps
    )
    spinor_input = probe.build(lazy=False).to_spinor((1, 0))

    out_periodic = pauli_multislice(
        spinor_input.copy(),
        crystal,
        vector_potential=A_unit,
        magnetic_field=B_unit,
        average_field=(0, 0, 2.2),
        algorithm=FourierMultislice(),
    )
    out_tiled = pauli_multislice(
        spinor_input.copy(),
        crystal,
        vector_potential=A_tiled,
        magnetic_field=B_tiled,
        average_field=(0, 0, 2.2),
        algorithm=FourierMultislice(),
    )

    a1, a2 = to_numpy(out_periodic.array), to_numpy(out_tiled.array)
    assert np.abs(a1 - a2).max() < 1e-13
    assert np.all(np.isfinite(a1))

    # mismatched (non-divisor) slice counts still fail loudly
    A_bad = A_unit.tile((1, 1, 3))
    with pytest.raises(ValueError, match="divides"):
        pauli_multislice(
            spinor_input.copy(),
            crystal,
            vector_potential=A_bad,
            magnetic_field=B_unit,
            algorithm=FourierMultislice(),
        )


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_field_builders_respect_device(device):
    """QuasiDipoleProjections.integrate_on_grid (the default integrator for
    VectorPotential/MagneticField) must return an array on the requested
    device, not silently ignore it. This directly covers a real GPU bug
    (integrate_on_grid always built on host via a hardcoded np.zeros,
    unconditionally returning NumPy even for device='gpu') that surfaced
    as a `ValueError: non-scalar numpy.ndarray cannot be used for fill`
    deep inside `generate_slices`' single-atomic-number fast path, for any
    single-element structure -- e.g. plain bcc Fe -- since that path skips
    the (correctly device-aware) explicit `xp.zeros` allocation used when
    multiple species or multiple slices are combined per chunk."""
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    set_magnetic_moments(atoms, np.tile([0.0, 0.0, 2.2], (len(atoms), 1)))

    A = VectorPotential(atoms, gpts=16, slice_thickness=1.435, device=device).build(
        lazy=False
    )
    B = MagneticField(atoms, gpts=16, slice_thickness=1.435, device=device).build(
        lazy=False
    )

    A_array, B_array = to_numpy(A.array), to_numpy(B.array)
    assert np.all(np.isfinite(A_array))
    assert np.all(np.isfinite(B_array))
    assert np.abs(A_array).max() > 0
    assert np.abs(B_array).max() > 0

    if device == "gpu":
        import cupy as cp

        assert isinstance(A.array, cp.ndarray)
        assert isinstance(B.array, cp.ndarray)


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_magnetization_field_builders_respect_device(device):
    """_MagnetizationMagnetics.generate_slices (shared by GPAWVectorPotential/
    GPAWMagneticField and their DFT-agnostic counterparts
    MagnetizationVectorPotential/MagnetizationMagneticField) computes
    everything through host-only FFT routines
    (calculate_vector_potential_from_magnetization, curl_fourier -- both
    hardcoded np.fft, independent of `device`) and never moved the result
    to the requested device before yielding it -- a second, independent
    instance of the same bug class as test_field_builders_respect_device,
    in the GPAW-density field-construction path rather than the
    quasi-dipole atomistic one. Exercised here via the DFT-agnostic
    builders (synthetic magnetization), avoiding the cost of a real GPAW
    calculation while covering the exact code path that was broken."""
    from abtem.magnetism.gpaw import (
        MagnetizationMagneticField,
        MagnetizationVectorPotential,
    )

    cell = np.diag([2.87, 2.87, 2.87])
    gpts3d = (16, 16, 16)
    rng = np.random.default_rng(3)
    magnetization = np.zeros((3,) + gpts3d)
    magnetization[2] = rng.random(gpts3d)  # collinear, along z

    A = MagnetizationVectorPotential(
        magnetization, cell, gpts=16, slice_thickness=1.435, device=device
    ).build(lazy=False)
    B = MagnetizationMagneticField(
        magnetization, cell, gpts=16, slice_thickness=1.435, device=device
    ).build(lazy=False)

    A_array, B_array = to_numpy(A.array), to_numpy(B.array)
    assert np.all(np.isfinite(A_array))
    assert np.all(np.isfinite(B_array))
    assert np.abs(A_array).max() > 0
    assert np.abs(B_array).max() > 0

    if device == "gpu":
        import cupy as cp

        assert isinstance(A.array, cp.ndarray)
        assert isinstance(B.array, cp.ndarray)


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_probe_gauge_origin_restores_lattice_periodicity(device):
    """A uniform B_avg makes the scanned image non-lattice-periodic.

    The non-periodic A_np = 1/2 B_avg x (r - r0) puts a probe at p in a
    constant vector potential ~ (p - r0). The paraxial operator is linear in
    A (no A^2 term), so that constant is not a pure gauge phase: it tilts the
    beam, which then drifts as it propagates by a position-dependent amount.
    Two probe positions separated by a lattice vector of the potential --
    which must be physically equivalent -- therefore disagree.

    Physically a beam entering parallel to a uniform axial B feels no force
    (v x B = 0), so it travels straight wherever it enters.
    `gauge_origin="probe"` puts r0 on each probe, enforcing that and
    restoring the lattice periodicity.

    The observable has to be angle-resolved: the tilt moves intensity around
    in reciprocal space but conserves the total, so a whole-grid sum is blind
    to it.
    """
    # 11 slices on 64^2: the fixed-origin spread is 1e-7 (100x the 1e-9
    # floor below) and the probe-centred one 1e-15
    atoms = bulk("Si", cubic=True) * (2, 2, 2)
    lattice = atoms.cell[0, 0] / 2          # the (2,2,*) tiling doubles it
    gpts = 64
    potential = abtem.Potential(atoms, gpts=gpts, slice_thickness=1.0).build(
        lazy=False
    )
    n_slices = potential.array.shape[0]
    extent = potential.extent[0]
    A, B = zero_fields(n_slices, gpts, extent, potential.slice_thickness)

    p = (0.3 * lattice, 0.2 * lattice)
    translated = (p[0], p[1] + lattice)     # a pure lattice translation
    # a small bright-field aperture: the tilt moves intensity across the
    # aperture edge, whereas a detector collecting nearly everything is as
    # blind as a whole-grid sum (the total is conserved)
    detector = abtem.AnnularDetector(inner=0.0, outer=4.0)

    def run(gauge_origin):
        probe = abtem.Probe(
            aperture=abtem.transfer.Vortex(
                quantum_number=1, semiangle_cutoff=20.0, soft=False
            ),
            energy=ENERGY,
            extent=extent,
            gpts=gpts,
            device=device,
        )
        waves = probe.build(
            scan=abtem.CustomScan(np.array([p, translated])), lazy=False
        ).to_spinor((1.0, 0.0))
        measurement = pauli_multislice(
            waves,
            potential,
            vector_potential=A,
            magnetic_field=B,
            average_field=(0.0, 0.0, 1.385),
            algorithm=FourierMultislice(),
            detectors=detector,
            gauge_origin=gauge_origin,
        )
        collected = to_numpy(measurement.array).sum(axis=0)   # sum spin
        return collected.reshape(2, -1).sum(axis=1)           # one number per position

    fixed = run(None)
    probe_centred = run("probe")

    def relative_spread(v):
        return abs(v[0] - v[1]) / abs(v[0])

    # the fixed origin must actually show the defect, otherwise the test is
    # not exercising anything
    assert relative_spread(fixed) > 1e-9
    assert relative_spread(probe_centred) < relative_spread(fixed) / 20


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_probe_gauge_origin_restores_periodicity_across_dask_chunks(device):
    """gauge_origin='probe' must be correct for a GridScan split across
    MULTIPLE dask chunks, not just for a single chunk or CustomScan.

    `_probe_gauge_origins` (called once per dask block inside the multislice
    loop) reads each member's position off that block's OWN
    ensemble_axes_metadata. CustomScan's PositionsAxis carries an explicit
    values array that slices correctly per block by construction, so testing
    only CustomScan (as the sibling test above does, with lazy=False to
    boot -- no chunking at all) cannot catch a bug specific to a chunked
    ScanAxis (offset + sampling). This regressed once already: the
    per-block metadata dask builds for a chunked GridScan axis reported the
    GLOBAL scan offset regardless of which chunk it was, so every chunk
    past the first got the wrong gauge origin for every member in it --
    `pauli_multislice` now forces the scan/position ensemble axes to a
    single dask chunk whenever gauge_origin='probe' is active specifically
    to sidestep this (see the comment there); this test is what would have
    caught the regression before it reached this file's smoke test.

    Two GridScan points separated by exactly one lattice vector -- which
    must be physically equivalent -- explicitly forced into two SEPARATE
    dask chunks so the second point can only be correct if the rechunk
    actually happens.
    """
    atoms = bulk("Si", cubic=True) * (2, 2, 2)
    lattice = atoms.cell[0, 0] / 2
    gpts = 64
    potential = abtem.Potential(atoms, gpts=gpts, slice_thickness=1.0).build(
        lazy=False
    )
    extent = potential.extent[0]
    n_slices = potential.array.shape[0]
    A, B = zero_fields(n_slices, gpts, extent, potential.slice_thickness)

    p = (0.3 * lattice, 0.2 * lattice)
    translated = (p[0], p[1] + lattice)
    detector = abtem.AnnularDetector(inner=0.0, outer=4.0)

    def run(gauge_origin, force_multiple_chunks):
        probe = abtem.Probe(
            aperture=abtem.transfer.Vortex(
                quantum_number=1, semiangle_cutoff=20.0, soft=False
            ),
            energy=ENERGY,
            extent=extent,
            gpts=gpts,
            device=device,
        )
        # a real GridScan (ScanAxis, not PositionsAxis), one point on each
        # of its two axes so p and translated land on grid indices (0,0)
        # and (0,1)
        scan = abtem.GridScan(
            start=p, end=translated, gpts=(1, 2), endpoint=True
        )
        waves = probe.build(scan=scan, lazy=True).to_spinor((1.0, 0.0))
        if force_multiple_chunks:
            # explicitly split the y scan axis (index 2: spin, scan-x,
            # scan-y) into one chunk per point, rather than relying on
            # dask's "auto" heuristic to do it for a 2-point axis
            waves = waves.rechunk({2: (1, 1)})
            assert waves._lazy_array.chunks[2] == (1, 1)
        measurement = pauli_multislice(
            waves,
            potential,
            vector_potential=A,
            magnetic_field=B,
            average_field=(0.0, 0.0, 1.385),
            algorithm=FourierMultislice(),
            detectors=detector,
            gauge_origin=gauge_origin,
        )
        collected = to_numpy(measurement.array).sum(axis=0)  # sum spin
        return collected.reshape(2, -1).sum(axis=1)  # one number per position

    fixed = run(None, force_multiple_chunks=True)
    probe_centred_multi_chunk = run("probe", force_multiple_chunks=True)
    probe_centred_single_chunk = run("probe", force_multiple_chunks=False)

    def relative_spread(v):
        return abs(v[0] - v[1]) / abs(v[0])

    assert relative_spread(fixed) > 1e-9
    assert relative_spread(probe_centred_multi_chunk) < relative_spread(fixed) / 20
    # the whole point: multiple chunks must agree with a single chunk to
    # near machine precision, not just be "better than the fixed origin"
    assert (
        relative_spread(probe_centred_multi_chunk)
        < 10 * relative_spread(probe_centred_single_chunk) + 1e-9
    )


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_probe_gauge_origin_custom_scan_is_correct_and_not_forced_to_one_chunk(
    device,
):
    """CustomScan's PositionsAxis carries explicit position values, which
    are correct under slicing by construction -- unlike GridScan's ScanAxis
    (offset + sampling; see the sibling dask-chunk test), so it does NOT
    need `pauli_multislice`'s single-chunk rechunk.

    This matters beyond correctness: forcing a whole scan into one dask
    block means every probe's wavefunction is held in device memory at
    once, which does not fit at production scan sizes (this is what
    actually happened -- the fix originally forced ALL scan/position axes
    into one block, which was correct but caused an out-of-memory error on
    a real 16x16 GridScan sweep). The library must leave CustomScan's normal
    chunking alone while still being correct.
    """
    atoms = bulk("Si", cubic=True) * (2, 2, 2)
    lattice = atoms.cell[0, 0] / 2
    gpts = 64
    potential = abtem.Potential(atoms, gpts=gpts, slice_thickness=1.0).build(
        lazy=False
    )
    extent = potential.extent[0]
    n_slices = potential.array.shape[0]
    A, B = zero_fields(n_slices, gpts, extent, potential.slice_thickness)

    p = (0.3 * lattice, 0.2 * lattice)
    translated = (p[0], p[1] + lattice)
    positions = [p, translated] + [
        (0.1 * lattice + i * 0.2 * lattice, 0.15 * lattice) for i in range(2)
    ]
    detector = abtem.AnnularDetector(inner=0.0, outer=4.0)

    def run(position_chunks):
        probe = abtem.Probe(
            aperture=abtem.transfer.Vortex(
                quantum_number=1, semiangle_cutoff=20.0, soft=False
            ),
            energy=ENERGY,
            extent=extent,
            gpts=gpts,
            device=device,
        )
        waves = probe.build(
            scan=abtem.CustomScan(np.array(positions)), lazy=True
        ).to_spinor((1.0, 0.0))
        position_axis = [
            i
            for i, m in enumerate(waves.ensemble_axes_metadata)
            if type(m).__name__ == "PositionsAxis"
        ][0]
        waves = waves.rechunk({position_axis: position_chunks})
        assert waves._lazy_array.chunks[position_axis] == position_chunks

        measurement = pauli_multislice(
            waves,
            potential,
            vector_potential=A,
            magnetic_field=B,
            average_field=(0.0, 0.0, 1.385),
            algorithm=FourierMultislice(),
            detectors=detector,
            gauge_origin="probe",
        )

        # pauli_multislice must leave the caller's position chunking alone
        # (the measurement keeps the spin and position axes of the waves)
        assert measurement.array.chunks[position_axis] == position_chunks

        collected = to_numpy(measurement.array).sum(axis=0)  # sum spin
        return collected.reshape(len(positions), -1).sum(axis=1)

    v_multi = run((1,) * len(positions))
    v_single = run((len(positions),))

    assert np.array_equal(v_multi, v_single)
    # and correct: p and its lattice translation agree (a fixed gauge origin
    # leaves them ~1e-7 apart here, see the sibling tests)
    assert abs(v_single[0] - v_single[1]) / abs(v_single[0]) < 1e-12


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_probe_gauge_origin_is_a_noop_without_average_field(device):
    """With no uniform field there is no A_np, so the gauge origin cannot
    matter -- the two settings must agree bit for bit."""
    a, gpts, n_slices = 2.71, 64, 4
    extent = 4 * a
    slice_thickness = 0.93

    A, B = zero_fields(n_slices, gpts, extent, slice_thickness)
    potential = vacuum_potential(n_slices, gpts, extent, slice_thickness)

    def run(gauge_origin):
        probe = abtem.Probe(
            energy=ENERGY, semiangle_cutoff=20.0, extent=extent, gpts=gpts,
            device=device,
        )
        waves = probe.build(
            scan=abtem.CustomScan(np.array([[a, a]])), lazy=False
        ).to_spinor((1.0, 0.0))
        return to_numpy(
            pauli_multislice(
                waves, potential, vector_potential=A, magnetic_field=B,
                algorithm=FourierMultislice(), gauge_origin=gauge_origin,
            ).array
        )

    assert np.array_equal(run(None), run("probe"))


def test_probe_gauge_origin_rejects_unsupported_settings():
    a, gpts, n_slices = 2.71, 64, 4
    extent = 4 * a
    slice_thickness = 0.93
    A, B = zero_fields(n_slices, gpts, extent, slice_thickness)
    potential = vacuum_potential(n_slices, gpts, extent, slice_thickness)

    def build():
        probe = abtem.Probe(
            energy=ENERGY, semiangle_cutoff=20.0, extent=extent, gpts=gpts
        )
        return probe.build(
            scan=abtem.CustomScan(np.array([[a, a]])), lazy=False
        ).to_spinor((1.0, 0.0))

    def run(**kwargs):
        return pauli_multislice(
            build(), potential, vector_potential=A, magnetic_field=B,
            **kwargs,
        )

    with pytest.raises(ValueError, match="gauge_origin must be"):
        run(average_field=(0.0, 0.0, 1.0), algorithm=FourierMultislice(),
            gauge_origin="bogus")

    # the series scheme does not carry the per-member ramps
    with pytest.raises(NotImplementedError, match="split-step"):
        run(average_field=(0.0, 0.0, 1.0), algorithm=RealSpaceMultislice(),
            gauge_origin="probe")

    # a non-axial B_avg makes A_np non-separable
    with pytest.raises(NotImplementedError, match="axial"):
        run(average_field=(0.5, 0.0, 1.0), algorithm=FourierMultislice(),
            gauge_origin="probe")
