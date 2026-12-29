"""A zero semiangle cutoff is a parallel beam (a plane wave).

The probe itself is well defined at a zero cutoff, and so is anything given explicit
parameters. Quantities abTEM would otherwise derive from the cutoff -- the Nyquist
and default scan sampling, the direct-beam radius, the default angular range of a
CTF, PRISM's plane-wave expansion -- are not, and must raise a ValueError that says
what to pass instead.
"""

import ase.build
import dask.array as da
import numpy as np
import pytest
from ase.spacegroup import crystal

from utils import each_angle_convention, grid_angle_by_hand  # noqa: F401

import abtem
from abtem.core.energy import energy2wavelength
from abtem.measurements import DiffractionPatterns
from abtem.prism.s_matrix import SMatrix
from abtem.transfer import CTF, Aperture, nyquist_sampling

ENERGY = 60e3


@pytest.fixture(scope="module")
def potential():
    atoms = ase.build.mx2("WSe2", vacuum=2) * (2, 1, 1)
    return abtem.Potential(atoms, sampling=0.1, slice_thickness=2)


def _haadf(probe, potential, scan):
    detector = abtem.AnnularDetector(70, 220)
    measurement = probe.scan(potential, scan=scan, detectors=detector)
    return measurement.compute().array


def test_nyquist_sampling_of_a_parallel_beam_raises():
    with pytest.raises(ValueError, match="semiangle_cutoff=0"):
        nyquist_sampling(0.0, ENERGY)

    with pytest.raises(ValueError, match="semiangle_cutoff=0"):
        Aperture(semiangle_cutoff=0.0, energy=ENERGY).nyquist_sampling


def test_nyquist_sampling_of_a_positive_cutoff_is_unchanged(each_angle_convention):
    wavelength = energy2wavelength(ENERGY)
    k_max = grid_angle_by_hand(20.0) / wavelength * 1e-3
    assert nyquist_sampling(20.0, ENERGY) == pytest.approx(1 / (4 * k_max), rel=1e-15)
    np.testing.assert_array_equal(
        nyquist_sampling(np.array([10.0, 20.0]), ENERGY),
        [nyquist_sampling(10.0, ENERGY), nyquist_sampling(20.0, ENERGY)],
    )


def test_default_scan_of_a_parallel_beam_raises(potential):
    parallel = abtem.Probe(energy=ENERGY, semiangle_cutoff=0)
    all_zero = abtem.Probe(
        energy=ENERGY, semiangle_cutoff=abtem.distributions.from_values([0.0, 0.0])
    )
    cases = [
        ("GridScan", parallel, abtem.GridScan()),
        ("LineScan", parallel, abtem.LineScan(start=(0, 0), end=(3, 4))),
        ("all-zero cutoff distribution", all_zero, abtem.GridScan()),
    ]
    for name, probe, scan in cases:
        with pytest.raises(ValueError, match="explicit `sampling` or `gpts`"):
            _haadf(probe, potential, scan)


def test_explicit_scan_of_a_parallel_beam_works(potential):
    probe = abtem.Probe(energy=ENERGY, semiangle_cutoff=0)

    one_position = _haadf(probe, potential, abtem.GridScan(gpts=1))
    grid = _haadf(probe, potential, abtem.GridScan(sampling=1.0))

    # a plane wave is translation invariant
    assert one_position.shape == (1, 1)
    assert grid.size > 1
    scale = np.abs(grid).max()
    np.testing.assert_allclose(grid, grid.flat[0], rtol=0, atol=1e-6 * scale)
    np.testing.assert_allclose(one_position.ravel(), grid.flat[0], atol=1e-6 * scale)


def test_default_scan_with_a_positive_cutoff_has_the_nyquist_sampling(potential):
    probe = abtem.Probe(energy=ENERGY, semiangle_cutoff=20)
    probe.grid.match(potential)
    scan = abtem.GridScan()
    scan.match_probe(probe)

    expected = nyquist_sampling(20, ENERGY)
    extent = np.array(potential.extent)
    assert scan.gpts == tuple(int(n) for n in np.ceil(np.round(extent / expected, 7)))
    # the points are rounded up, so the pitch is never coarser than Nyquist
    assert all(pitch <= expected * (1 + 1e-9) for pitch in scan.sampling)


def test_prism_rejects_a_non_positive_cutoff(potential):
    for semiangle_cutoff in (0.0, -5.0):
        with pytest.raises(ValueError, match="positive 'semiangle_cutoff'"):
            SMatrix(
                potential=potential, energy=ENERGY, semiangle_cutoff=semiangle_cutoff
            )


@pytest.fixture(scope="module")
def parallel_beam_patterns():
    atoms = ase.build.mx2("WSe2", vacuum=2) * (2, 1, 1)
    potential = abtem.Potential(atoms, sampling=(0.1, 0.07), slice_thickness=2)
    probe = abtem.Probe(energy=ENERGY, semiangle_cutoff=0)
    return probe.multislice(potential).diffraction_patterns().compute()


def test_block_direct_of_a_parallel_beam_needs_an_explicit_radius(
    parallel_beam_patterns,
):
    assert parallel_beam_patterns.metadata["semiangle_cutoff"] == 0

    with pytest.raises(ValueError, match="Pass `radius` explicitly"):
        parallel_beam_patterns.block_direct()


def test_block_direct_remedy_blocks_only_the_zero_angle_pixel(parallel_beam_patterns):
    patterns = parallel_beam_patterns

    blocked = patterns.block_direct(radius=0, margin=False)

    changed = np.argwhere(blocked.array != patterns.array)
    center = tuple(n // 2 for n in patterns.shape[-2:])
    assert [tuple(index) for index in changed] == [center]


@pytest.mark.parametrize("extent", [(19.525, 19.525), (10.0, 14.0)])
def test_block_direct_of_radius_zero_blocks_the_zero_angle_pixel_on_every_grid(extent):
    # The zero-angle coordinate of a float32 grid is on some grids a tiny number of
    # either sign instead of 0, which a radius of exactly 0 does not reach.
    missed = []
    for gpts in range(32, 301):
        shape = (gpts, gpts + 4)
        patterns = abtem.measurements.DiffractionPatterns(
            np.ones(shape, dtype=np.float32),
            sampling=(1 / extent[0], 1 / extent[1]),
            fftshift=True,
            metadata={"energy": ENERGY},
        )
        blocked = patterns.block_direct(radius=0, margin=False).array
        zeroed = [tuple(int(i) for i in z) for z in np.argwhere(blocked == 0)]
        if zeroed != [(shape[0] // 2, shape[1] // 2)]:
            missed.append(gpts)

    assert missed == []


@pytest.mark.parametrize("fftshift", [True, False])
def test_block_direct_of_a_small_radius_blocks_only_the_zero_angle_pixel(fftshift):
    # 41 x 50 points at 1 / 10 and 1 / 7 per Angstrom: the zero pixel of the first
    # axis is at a coordinate of 1e-14 rather than 0, and the two angular samplings
    # differ.
    patterns = abtem.measurements.DiffractionPatterns(
        np.ones((41, 50), dtype=np.float32),
        sampling=(1 / 10.0, 1 / 7.0),
        fftshift=fftshift,
        metadata={"energy": ENERGY},
    )
    center = (20, 25) if fftshift else (0, 0)

    for radius in (0, 1e-6, 0.4 * min(patterns.angular_sampling)):
        blocked = patterns.block_direct(radius=radius, margin=False).array
        zeroed = [tuple(int(i) for i in z) for z in np.argwhere(blocked == 0)]
        assert zeroed == [center]


@pytest.mark.parametrize("fftshift", [True, False])
def test_reciprocal_coordinates_are_whole_multiples_of_the_sampling(fftshift):
    # Zero frequency is then exactly 0 and opposite frequencies are exact negatives,
    # so bandlimit(inner=0) removes the zero-angle pixel on every grid.
    sampling = (1 / 19.525, 1 / 10.0)
    for gpts in range(32, 301):
        shape = (gpts, gpts + 3)
        patterns = abtem.measurements.DiffractionPatterns(
            np.ones(shape, dtype=np.float32),
            sampling=sampling,
            fftshift=fftshift,
            metadata={"energy": ENERGY},
        )
        for coordinates, n, d in zip(patterns.coordinates, shape, sampling):
            expected = (np.arange(n) - n // 2) * d
            if not fftshift:
                expected = np.fft.ifftshift(expected)
            np.testing.assert_array_equal(np.asarray(coordinates), expected)

        center = (shape[0] // 2, shape[1] // 2) if fftshift else (0, 0)
        assert patterns.bandlimit().array[center] == 0, gpts


def test_block_direct_with_a_positive_cutoff_keeps_the_margin(potential):
    probe = abtem.Probe(energy=ENERGY, semiangle_cutoff=20)
    patterns = probe.multislice(potential).diffraction_patterns().compute()

    expected = patterns.bandlimit(20 + max(patterns.angular_sampling), outer=np.inf)

    np.testing.assert_array_equal(patterns.block_direct().array, expected.array)


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("fftshift", [False, True])
def test_block_direct_without_a_cutoff_blocks_only_the_zero_angle_pixel(
    fftshift, lazy
):
    array = np.ones((15, 20), dtype=np.float32)
    if lazy:
        array = da.from_array(array)
    patterns = DiffractionPatterns(
        array, sampling=(0.05, 0.04), fftshift=fftshift, metadata={"energy": 100e3}
    )
    assert "semiangle_cutoff" not in patterns.metadata

    blocked = patterns.block_direct().compute()

    zeroed = np.argwhere(blocked.array == 0)
    zero_angle = (7, 10) if fftshift else (0, 0)
    assert [tuple(index) for index in zeroed] == [zero_angle]


def test_block_direct_without_a_cutoff_keeps_the_first_order_reflections():
    atoms = crystal(
        ["Sr", "Ti", "O"],
        basis=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)],
        spacegroup=221,
        cellpar=[3.905] * 3 + [90] * 3,
    )
    potential = abtem.Potential(atoms, sampling=0.1)
    waves = abtem.PlaneWave(energy=100e3).multislice(potential)
    patterns = waves.diffraction_patterns(max_angle=None, fftshift=True).compute()

    blocked = patterns.block_direct()

    center = tuple(n // 2 for n in patterns.shape[-2:])
    first_order = (center[0] + 1, center[1])
    assert patterns.array[first_order] > 0
    assert blocked.array[first_order] == patterns.array[first_order]
    assert blocked.array[center] == 0


def test_ctf_default_angular_range_of_a_parallel_beam_raises():
    ctf = CTF(energy=ENERGY, semiangle_cutoff=0, defocus=50)

    with pytest.raises(ValueError, match="Pass `max_angle` explicitly"):
        ctf.profiles()

    with pytest.raises(ValueError, match="Pass `max_angle` explicitly"):
        ctf.to_diffraction_patterns()

    # the remedy works
    assert ctf.profiles(max_angle=30).shape[-1] > 1
    assert ctf.to_diffraction_patterns(max_angle=30).shape == (128, 128)


def test_ctf_to_diffraction_patterns_without_an_aperture():
    """An infinite cutoff (the CTF default) takes the 50 mrad range of CTF.profiles."""
    ctf = CTF(energy=ENERGY, defocus=50)

    patterns = ctf.to_diffraction_patterns()

    reference = ctf.to_diffraction_patterns(max_angle=50)
    np.testing.assert_allclose(patterns.sampling, reference.sampling)
    np.testing.assert_array_equal(patterns.array, reference.array)
