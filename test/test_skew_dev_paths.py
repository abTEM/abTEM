"""Code paths added to dev that a skewed (non-orthogonal) in-plane cell can reach:
each is either skew-aware or refuses the cell with a NotImplementedError, never
silently computing on the Cartesian axes."""

import numpy as np
import pytest
from ase import Atoms

import abtem
from abtem.core.backend import asnumpy
from abtem.core.energy import energy2wavelength
from abtem.core.grid import Grid
from abtem.inelastic.core_loss import SubshellTransitions
from abtem.multislice import (
    _apply_tilt_to_free_space_propagator_array,
    _tilted_exact_free_space_propagator_array,
)

from utils import gpu

A, C = 2.46, 3.0
CELL_2D = np.array(
    [[A, 0.0], [A * np.cos(np.deg2rad(60)), A * np.sin(np.deg2rad(60))]]
)


def _hexagonal_potential(gpts=(32, 32), **kwargs):
    cell = np.zeros((3, 3))
    cell[:2, :2] = CELL_2D
    cell[2, 2] = C
    atoms = Atoms("C", cell=cell, pbc=True, positions=[(0.3, 0.2, 1.0)]) * (3, 3, 1)
    return abtem.Potential(atoms, gpts=gpts, slice_thickness=C, **kwargs)


def _skew_grid(gpts=(32, 32)):
    cell = CELL_2D * 3
    grid = Grid(gpts=gpts, extent=tuple(np.linalg.norm(cell, axis=1)), cell=cell)
    assert not grid.is_orthogonal
    return grid, cell


UNEQUAL_CELL = np.array(
    [[7.0, 0.0], [11.0 * np.cos(np.deg2rad(70)), 11.0 * np.sin(np.deg2rad(70))]]
)


def _numpy_k(gpts, cell):
    """Cartesian frequencies [1/Å] of the pixels of a skewed grid in FFT order,
    from the reciprocal basis b = inv(cell).T as h1 b1 + h2 b2 (plain NumPy)."""
    b = np.linalg.inv(np.asarray(cell, dtype=float)).T
    h1 = np.rint(gpts[0] * np.fft.fftfreq(gpts[0]))[:, None]
    h2 = np.rint(gpts[1] * np.fft.fftfreq(gpts[1]))[None]
    kx = h1 * b[0, 0] + h2 * b[1, 0]
    ky = h1 * b[0, 1] + h2 * b[1, 1]
    return kx, ky


def _skewed_waves(device, gpts=(24, 20), cell=UNEQUAL_CELL):
    array = np.ones(gpts, dtype=np.complex64)
    if device != "cpu":
        import cupy as cp

        array = cp.asarray(array)
    return abtem.Waves(
        array, energy=100e3, extent=tuple(np.linalg.norm(cell, axis=1)), cell=cell
    )


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_paraxial_tilt_translates_by_the_physical_frequency_on_a_skewed_grid(device):
    cell, gpts = UNEQUAL_CELL, (24, 20)
    sampling = tuple(np.linalg.norm(cell, axis=1) / np.array(gpts))
    tilt, thickness = (2.0, -3.0), 10.0

    array = np.ones((1,) + gpts, dtype=np.complex64)
    if device != "cpu":
        import cupy as cp

        array = cp.asarray(array)
    actual = _apply_tilt_to_free_space_propagator_array(
        array, sampling, thickness, tilt, cell=cell
    )

    kx, ky = _numpy_k(gpts, cell)
    phase = -2 * np.pi * thickness * (
        kx * np.tan(tilt[0] / 1e3) + ky * np.tan(tilt[1] / 1e3)
    )
    np.testing.assert_allclose(asnumpy(actual)[0], np.exp(1j * phase), atol=1e-5)

    # not the factor of the pixel axes
    orthogonal = _apply_tilt_to_free_space_propagator_array(
        array, sampling, thickness, tilt
    )
    assert np.abs(asnumpy(orthogonal)[0] - np.exp(1j * phase)).max() > 1e-3


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_exact_tilted_propagator_follows_the_reciprocal_metric_on_a_skewed_grid(
    device,
):
    cell, gpts = UNEQUAL_CELL, (24, 20)
    sampling = tuple(np.linalg.norm(cell, axis=1) / np.array(gpts))
    energy, thickness, tilt = 100e3, 5.0, np.array([[1.5, 0.5]])

    actual = _tilted_exact_free_space_propagator_array(
        thickness, gpts, sampling, energy, tilt, device, cell=cell
    )[0]

    wavelength = energy2wavelength(energy)
    K = 1 / wavelength
    tan = np.tan(tilt[0] / 1e3)
    norm = np.sqrt(1 + (tan**2).sum())
    ktx, kty, kzt = K * tan[0] / norm, K * tan[1] / norm, K / norm
    kx, ky = _numpy_k(gpts, cell)
    kz = np.sqrt(K**2 - (kx + ktx) ** 2 - (ky + kty) ** 2)
    expected = np.exp(2j * np.pi * thickness * (kz - kzt))
    np.testing.assert_allclose(asnumpy(actual), expected, atol=2e-4)


def _numpy_antialias(gpts, sampling, cell):
    """The antialiasing aperture: a raised-cosine taper in the physical |k|."""
    cutoff = abtem.config.get("antialias.cutoff") / max(sampling) / 2
    taper = abtem.config.get("antialias.taper") / max(sampling)
    kx, ky = _numpy_k(gpts, cell)
    r = np.sqrt(kx**2 + ky**2)
    ramp = 0.5 * (1 + np.cos(np.pi * (r - cutoff + taper) / taper))
    return np.where(r > cutoff, 0.0, np.where(r > cutoff - taper, ramp, 1.0))


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_antialias_aperture_is_a_disk_in_the_physical_frequency(device):
    from abtem.antialias import AntialiasAperture, antialias_aperture
    from abtem.core.backend import get_array_module

    waves = _skewed_waves(device)
    gpts, sampling, cell = waves.gpts, waves.sampling, UNEQUAL_CELL
    expected = _numpy_antialias(gpts, sampling, cell)
    # the taper must reach both the pass and the stop band, or the test is blind
    assert 0.1 < np.mean(expected) < 0.9
    xp = get_array_module(device)

    np.testing.assert_allclose(
        asnumpy(antialias_aperture(gpts, sampling, xp, cell=cell)),
        expected,
        atol=1e-4,
    )
    # the object passes the cell of the waves on
    np.testing.assert_allclose(
        asnumpy(AntialiasAperture().get_array(waves)), expected, atol=1e-4
    )
    # and differs from the aperture of the pixel axes
    pixel_axes = antialias_aperture(gpts, sampling, xp)
    assert np.abs(asnumpy(pixel_axes) - expected).max() > 0.1


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("order", [1, "exact"])
def test_free_space_propagator_of_a_skewed_grid_matches_a_numpy_oracle(device, order):
    from abtem.multislice import FreeSpacePropagator

    waves = _skewed_waves(device)
    thickness, energy = 5.0, 100e3
    wavelength = energy2wavelength(energy)
    kx, ky = _numpy_k(waves.gpts, UNEQUAL_CELL)
    k2 = kx**2 + ky**2
    if order == 1:
        phase = -np.pi * wavelength * thickness * k2
    else:
        phase = 2 * np.pi * thickness * (np.sqrt(1 / wavelength**2 - k2) - 1 / wavelength)
    expected = np.exp(1j * phase) * _numpy_antialias(
        waves.gpts, waves.sampling, UNEQUAL_CELL
    )

    actual = FreeSpacePropagator._calculate_array(waves, thickness, order=order)
    np.testing.assert_allclose(asnumpy(actual), expected, atol=1e-4)


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_tilted_exact_propagator_of_waves_includes_the_skewed_antialias(device):
    from abtem.multislice import FreeSpacePropagator

    waves = _skewed_waves(device)
    waves = abtem.Waves(
        waves.array,
        energy=100e3,
        extent=waves.extent,
        cell=UNEQUAL_CELL,
        metadata={"base_tilt_x": 1.5, "base_tilt_y": 0.5},
    )
    thickness = 5.0
    wavelength = energy2wavelength(100e3)
    K = 1 / wavelength
    tan = np.tan(np.array([1.5, 0.5]) / 1e3)
    norm = np.sqrt(1 + (tan**2).sum())
    ktx, kty, kzt = K * tan[0] / norm, K * tan[1] / norm, K / norm
    kx, ky = _numpy_k(waves.gpts, UNEQUAL_CELL)
    kz = np.sqrt(K**2 - (kx + ktx) ** 2 - (ky + kty) ** 2)
    expected = np.exp(2j * np.pi * thickness * (kz - kzt)) * _numpy_antialias(
        waves.gpts, waves.sampling, UNEQUAL_CELL
    )

    actual = FreeSpacePropagator._calculate_array(waves, thickness, order="exact")
    np.testing.assert_allclose(asnumpy(actual), expected, atol=2e-4)


def test_tilted_multislice_on_a_skewed_grid_is_not_the_orthogonal_one():
    potential = _hexagonal_potential().build(lazy=False)
    assert not potential.grid.is_orthogonal
    waves = {}
    for tilt in [(0.0, 0.0), (10.0, 6.0)]:
        wave = abtem.PlaneWave(energy=100e3, tilt=tilt).multislice(potential)
        waves[tilt] = asnumpy(wave.compute().array)
    # tilting changes the exit wave (a tilt that was dropped would not)
    assert np.abs(waves[(10.0, 6.0)] - waves[(0.0, 0.0)]).max() > 1e-3


def test_crop_refuses_a_skewed_grid():
    potential = _hexagonal_potential().build(lazy=False)
    waves = abtem.PlaneWave(energy=100e3).multislice(potential).compute()
    assert waves.grid.cell is not None

    with pytest.raises(NotImplementedError, match="skewed"):
        waves.crop((5.0, 5.0), centered=True)
    with pytest.raises(NotImplementedError, match="skewed"):
        waves.window("hann", margin=1.0)
    # a window without a margin is a taper along the lattice axes
    assert waves.window("hann").array.shape == waves.array.shape


def test_core_loss_refuses_a_skewed_grid():
    potential = _hexagonal_potential()
    probe = abtem.Probe(energy=100e3, semiangle_cutoff=20)
    transition_potential = SubshellTransitions(
        Z=6, n=1, l=0, xc="PBE", order=1, epsilon=10
    )
    with pytest.raises(NotImplementedError, match="skewed"):
        probe.transition_potential_scan(potential, transition_potential)


def test_compressed_prism_refuses_a_skewed_grid():
    potential = _hexagonal_potential()
    s_matrix = abtem.SMatrix(
        energy=100e3,
        semiangle_cutoff=20,
        potential=potential,
        interpolation=2,
        downsample=False,
        upsample=True,
    )
    with pytest.raises(NotImplementedError, match="skewed"):
        s_matrix.reduce(scan=(0.0, 0.0))
    with pytest.raises(NotImplementedError, match="skewed"):
        s_matrix.build()


def _gaussian_patterns(cell, device="cpu"):
    """Diffraction patterns of a skewed cell holding one centred Gaussian blob."""
    gpts = (48, 48)
    extent = tuple(np.linalg.norm(cell, axis=1))
    grid = Grid(gpts=gpts, extent=extent, cell=cell)
    kx, ky = grid.k_components(np)
    wavelength = energy2wavelength(100e3)
    alpha = np.sqrt(kx**2 + ky**2) * wavelength * 1e3
    array = np.exp(-((alpha / 25.0) ** 2)).astype(np.float32)
    dp = abtem.measurements.DiffractionPatterns(
        array,
        sampling=grid.sampling,
        fftshift=False,
        metadata={"energy": 100e3, "cell": tuple(map(tuple, cell))},
    )
    return (dp if device == "cpu" else dp.to_gpu()), alpha


def sensitivity(alpha):
    return 0.2 + 0.8 * np.clip(alpha / 60.0, 0.0, 1.0)


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_detector_sensitivity_uses_the_physical_angle_on_a_skewed_grid(device):
    cell = CELL_2D * 3
    dp, alpha = _gaussian_patterns(cell, device)
    inner, outer = 10.0, 50.0

    inside = (alpha >= inner) & (alpha < outer)
    host = asnumpy(dp.array)
    expected = np.sum(host * np.where(inside, sensitivity(alpha), 0.0))

    actual = dp.integrate_radial(inner, outer, sensitivity=sensitivity).array
    np.testing.assert_allclose(asnumpy(actual), expected, rtol=2e-5)

    binned = dp.polar_binning(2, 1, inner, outer, sensitivity=sensitivity)
    edges = np.linspace(inner, outer, 3)
    expected_bins = [
        np.sum(
            host
            * np.where((alpha >= lo) & (alpha < hi), sensitivity(alpha), 0.0)
        )
        for lo, hi in zip(edges[:-1], edges[1:])
    ]
    np.testing.assert_allclose(
        np.ravel(asnumpy(binned.array)), expected_bins, rtol=2e-5
    )

    # the region of the detector is its efficiency [%]
    detector = abtem.AnnularDetector(inner, outer, sensitivity=sensitivity)
    region = asnumpy(detector.get_detector_region(dp, fftshift=False).array) / 100.0
    np.testing.assert_allclose(np.sum(host * region), expected, rtol=2e-5)


def test_bloch_cbed_refuses_a_skewed_probe_grid():
    from test_bloch_waves import _cbed_silicon

    bloch_waves, probe, _ = _cbed_silicon()
    cell = CELL_2D * 3
    skewed = abtem.Probe(
        energy=200e3,
        semiangle_cutoff=9.0,
        gpts=(32, 32),
        extent=tuple(np.linalg.norm(cell, axis=1)),
        cell=cell,
    )
    assert not skewed.grid.is_orthogonal
    with pytest.raises(NotImplementedError, match="skewed"):
        bloch_waves.calculate_cbed_patterns(skewed, 10.0)
    # the orthogonal probe is not refused
    bloch_waves.calculate_cbed_patterns(probe, 10.0)


def _numpy_alpha(shape, cell, steps):
    """Scattering angle [mrad] of each fftshifted pixel from h1 b1 + h2 b2, the
    pixel step being `steps` times the reciprocal vectors of `cell`."""
    b = np.linalg.inv(cell).T * np.asarray(steps)[:, None]
    h1 = np.fft.fftshift(np.fft.fftfreq(shape[0], 1 / shape[0]))
    h2 = np.fft.fftshift(np.fft.fftfreq(shape[1], 1 / shape[1]))
    k = h1[:, None, None] * b[0] + h2[None, :, None] * b[1]
    return np.linalg.norm(k, axis=-1) * energy2wavelength(100e3) * 1e3


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize(
    "kwargs, steps",
    [({"gpts": (96, 72)}, (0.5, 2 / 3)), ({"sampling": (0.02, 0.05)}, None)],
)
def test_interpolate_rescales_the_cell_of_skewed_patterns(device, kwargs, steps):
    cell = UNEQUAL_CELL
    assert abs(np.linalg.norm(cell[0]) - np.linalg.norm(cell[1])) > 1
    grid = Grid(gpts=(48, 48), extent=tuple(np.linalg.norm(cell, axis=1)), cell=cell)
    kx, ky = grid.k_components(np)
    wavelength = energy2wavelength(100e3)
    alpha = np.sqrt(kx**2 + ky**2) * wavelength * 1e3
    dp = abtem.measurements.DiffractionPatterns(
        np.exp(-((alpha / 25.0) ** 2)).astype(np.float32),
        sampling=grid.sampling,
        fftshift=False,
        metadata={"energy": 100e3, "cell": tuple(map(tuple, cell))},
    )
    if device != "cpu":
        dp = dp.to_gpu()

    new = dp.interpolate(**kwargs)
    if steps is None:
        steps = np.array(new.sampling) / np.array(dp.sampling)
    expected_cell = cell / np.asarray(steps)[:, None]
    np.testing.assert_allclose(new.metadata["cell"], expected_cell, rtol=1e-12)

    # the radial integral uses the physical angle of every pixel
    inner, outer = 10.0, 40.0
    alpha_new = _numpy_alpha(new.shape[-2:], cell, steps)
    array = asnumpy(new.to_cpu().array)
    if not new.fftshift:
        array = np.fft.fftshift(array, axes=(-2, -1))
    expected = np.sum(array * ((alpha_new >= inner) & (alpha_new < outer)))
    actual = new.integrate_radial(inner, outer).array
    np.testing.assert_allclose(asnumpy(actual), expected, rtol=1e-5)


def _skewed_images(cell, gpts=(16, 12), complex_=False):
    from abtem.measurements import Images

    rng = np.random.default_rng(0)
    array = rng.random(gpts).astype(np.float32)
    if complex_:
        array = array + 1j * rng.random(gpts).astype(np.float32)
    extent = np.linalg.norm(cell, axis=1)
    return Images(
        array,
        sampling=tuple(extent / np.array(gpts)),
        metadata={"cell": tuple(map(tuple, cell))},
    )


def test_images_tile_scales_the_cell_rows_by_the_repetitions():
    from abtem.core.grid import reciprocal_cell

    images = _skewed_images(UNEQUAL_CELL)
    tiled = images.tile((2, 3))
    expected = UNEQUAL_CELL * np.array([[2], [3]])
    np.testing.assert_allclose(tiled.metadata["cell"], expected, rtol=1e-12)
    assert tiled.shape[-2:] == (32, 36)

    # the diffractogram's pixel step is the reciprocal lattice of the tiled cell
    diffractogram = tiled.diffractograms()
    np.testing.assert_allclose(
        reciprocal_cell(diffractogram.metadata["cell"]),
        reciprocal_cell(UNEQUAL_CELL) / np.array([[2], [3]]),
        rtol=1e-12,
    )


def test_images_crop_refuses_a_skewed_cell():
    images = _skewed_images(UNEQUAL_CELL)
    with pytest.raises(NotImplementedError, match="skewed"):
        images.crop((3.0, 3.0))
    # an orthogonal cell is cropped as before
    orthogonal = _skewed_images(np.diag([7.0, 11.0]))
    assert orthogonal.crop((3.5, 5.5)).shape[-2:] == (8, 6)


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_waves_tile_tiles_the_cell_of_a_skewed_grid(device):
    cell = UNEQUAL_CELL
    extent = tuple(np.linalg.norm(cell, axis=1))
    rng = np.random.default_rng(1)
    array = (rng.random((16, 12)) + 1j * rng.random((16, 12))).astype(np.complex64)
    if device != "cpu":
        import cupy as cp

        array = cp.asarray(array)
    waves = abtem.Waves(array, energy=100e3, extent=extent, cell=cell)

    tiled = waves.tile((2, 3))
    np.testing.assert_allclose(tiled.grid.cell, cell * np.array([[2], [3]]))
    np.testing.assert_allclose(tiled.sampling, waves.sampling)
    np.testing.assert_array_equal(
        asnumpy(tiled.array), np.tile(asnumpy(array), (2, 3))
    )


def test_gaussian_filters_refuse_a_skewed_cell():
    from abtem.measurements import DiffractionPatterns
    from abtem.core.axes import ScanAxis

    images = _skewed_images(UNEQUAL_CELL)
    with pytest.raises(NotImplementedError, match="skewed"):
        images.gaussian_filter(0.5)
    # orthogonal images are filtered as before
    _skewed_images(np.diag([7.0, 11.0])).gaussian_filter(0.5)

    def patterns(cell):
        return DiffractionPatterns(
            np.random.default_rng(0).random((6, 5, 12, 12)),
            sampling=0.1,
            ensemble_axes_metadata=[
                ScanAxis(sampling=0.5, _main=True),
                ScanAxis(sampling=0.5, _main=True),
            ],
            metadata={"energy": 100e3, "cell": tuple(map(tuple, cell))},
        )

    with pytest.raises(NotImplementedError, match="skewed"):
        patterns(UNEQUAL_CELL).gaussian_source_size(0.6)
    patterns(np.diag([7.0, 11.0])).gaussian_source_size(0.6)


def _to_device(array, device):
    if device == "cpu":
        return array
    import cupy as cp

    return cp.asarray(array)


def _unequal_patterns(device, array=None, gpts=(24, 20), fftshift=True):
    """Diffraction patterns on UNEQUAL_CELL (|a1| = 7, |a2| = 11, 70 degrees)."""
    from abtem.measurements import DiffractionPatterns

    extent = np.linalg.norm(UNEQUAL_CELL, axis=1)
    if array is None:
        array = np.ones(gpts, dtype=np.float32)
    return DiffractionPatterns(
        _to_device(array, device),
        sampling=tuple(1 / extent),
        fftshift=fftshift,
        metadata={"energy": 100e3, "cell": tuple(map(tuple, UNEQUAL_CELL))},
    )


def _shifted_k(gpts):
    """Cartesian frequency [1/Å] of every pixel of an fftshifted pattern."""
    kx, ky = _numpy_k(gpts, UNEQUAL_CELL)
    return np.fft.fftshift(kx), np.fft.fftshift(ky)


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("units", ["1/Å", "mrad"])
def test_center_of_mass_of_skewed_patterns_is_the_cartesian_centroid(device, units):
    gpts = (24, 20)
    rng = np.random.default_rng(3)
    array = rng.random(gpts).astype(np.float32) ** 4
    kx, ky = _shifted_k(gpts)

    com = _unequal_patterns(device, array).center_of_mass(units=units).array
    scale = 1.0 if units == "1/Å" else energy2wavelength(100e3) * 1e3
    expected = (np.sum(array * kx) + 1j * np.sum(array * ky)) / array.sum() * scale

    # the two components differ by an order of magnitude, so a swap cannot pass
    assert abs(abs(expected.real) - abs(expected.imag)) > 0.1 * abs(expected)
    np.testing.assert_allclose(asnumpy(com), expected, rtol=1e-4)


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_max_angles_of_skewed_patterns_are_the_inscribed_circle(device):
    gpts = (24, 20)
    patterns = _unequal_patterns(device, gpts=gpts)

    # the Nyquist parallelogram h_i in [-n_i/2, n_i/2] has the edges k . a_i = n_i/2
    # at the distance n_i / (2 |a_i|) from the origin
    lengths = np.linalg.norm(UNEQUAL_CELL, axis=1)
    distances = np.array(gpts) / (2 * lengths)
    assert abs(distances[0] - distances[1]) > 0.1 * distances.min()
    expected = distances.min() * energy2wavelength(100e3) * 1e3
    np.testing.assert_allclose(patterns.max_angles, (expected, expected), rtol=1e-6)


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_bandlimit_of_skewed_patterns_keeps_the_physical_annulus(device):
    gpts = (24, 20)
    kx, ky = _shifted_k(gpts)
    alpha = np.sqrt(kx**2 + ky**2) * energy2wavelength(100e3) * 1e3
    inner, outer = 12.0, 25.0
    expected = ((alpha > inner) & (alpha < outer)).astype(np.float32)
    assert 0.1 < expected.mean() < 0.9

    limited = _unequal_patterns(device, gpts=gpts).bandlimit(inner, outer)
    np.testing.assert_array_equal(asnumpy(limited.array), expected)


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_integrate_gradient_on_a_skewed_cell_recovers_the_potential(device):
    gpts = (24, 20)
    b = np.linalg.inv(UNEQUAL_CELL).T
    extent = np.linalg.norm(UNEQUAL_CELL, axis=1)
    i, j = np.meshgrid(np.arange(gpts[0]), np.arange(gpts[1]), indexing="ij")
    positions = (
        i[..., None] * UNEQUAL_CELL[0] / gpts[0]
        + j[..., None] * UNEQUAL_CELL[1] / gpts[1]
    )
    # two lattice harmonics with different indices and amplitudes
    harmonics = [((1, 0), 1.0), ((1, 2), 0.4)]
    truth = np.zeros(gpts)
    gradient = np.zeros(gpts, dtype=complex)
    for (h1, h2), amplitude in harmonics:
        g = h1 * b[0] + h2 * b[1]
        phase = 2 * np.pi * positions @ g
        truth += amplitude * np.cos(phase)
        slope = -2 * np.pi * amplitude * np.sin(phase)
        gradient += slope * g[0] + 1j * slope * g[1]

    from abtem.measurements import Images

    images = Images(
        _to_device(gradient.astype(np.complex64), device),
        sampling=tuple(extent / np.array(gpts)),
        metadata={"cell": tuple(map(tuple, UNEQUAL_CELL))},
    )
    actual = asnumpy(images.integrate_gradient().array)
    np.testing.assert_allclose(actual, truth - truth.min(), atol=2e-4)


@pytest.mark.parametrize(
    "build",
    [
        lambda cell: abtem.PlaneWave(energy=100e3, gpts=(24, 20), cell=cell),
        lambda cell: abtem.Probe(energy=100e3, gpts=(24, 20), cell=cell),
        lambda cell: abtem.Waves(
            np.ones((24, 20), dtype=np.complex64), energy=100e3, cell=cell
        ),
    ],
    ids=["PlaneWave", "Probe", "Waves"],
)
def test_the_extent_of_a_skewed_grid_defaults_to_the_lattice_vector_lengths(build):
    waves = build(UNEQUAL_CELL)
    np.testing.assert_allclose(waves.extent, (7.0, 11.0))
    np.testing.assert_allclose(waves.sampling, (7.0 / 24, 11.0 / 20))
    np.testing.assert_allclose(waves.grid.cell, UNEQUAL_CELL)
    assert not waves.grid.is_orthogonal
