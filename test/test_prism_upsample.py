"""Tests of the upsampled (C-PRISM) scattering matrix, ``SMatrix(upsample=True)``."""

import functools

import numpy as np
import pytest
from ase.build import bulk
from test_prism import _aberrated_ctf
from utils import devices, to_host_array

import abtem
from abtem import (
    CompressedSMatrixArray,
    CustomScan,
    GridScan,
    Potential,
    Probe,
    SMatrix,
)
from abtem.core.backend import get_array_module
from abtem.distributions import uniform
from abtem.prism.s_matrix import SMatrixArray
from abtem.waves import Waves

# Every test that runs array code is parametrized over the device: the
# compression (``eigh`` on the Gram matrix), the mode contractions and the
# stitched pattern assembly all branch on the array module, and those branches
# are only exercised when the tests also run on the GPU. Tests of pure Python
# validation or grid arithmetic are left unparametrized and say so.

# Shared kwargs for the small vacuum SMatrix constructions used throughout
# this module; the varying kwargs (interpolation, upsample, tolerance,
# device, ...) stay explicit at each call site.
_VACUUM_KWARGS = dict(extent=20, gpts=128, energy=100e3, semiangle_cutoff=20)


def _small_potential(gpts=96, repetitions=(2, 2, 3), device="cpu"):
    atoms = bulk("Si", cubic=True) * repetitions
    # The uniform slicing these tests were written for: the fewest slices no
    # thicker than 2 Å (`slice_thickness=2` is slicing commensurate with the planes).
    num_slices = int(np.ceil(atoms.cell[2, 2] / 2 - 1e-9))
    return Potential(atoms, gpts=gpts, num_slices=num_slices, device=device)


def _relative_error(measurement, reference):
    measurement, reference = to_host_array(measurement), to_host_array(reference)
    return np.sqrt(((measurement - reference) ** 2).mean()) / reference.mean()


def _assert_chunking_unchanged(whole, chunked, what):
    """The chunked reduction must reproduce the unchunked one.

    Not bit for bit: the chunk size sets the row count of the lattice matrix
    products, and BLAS picks its kernel (hence its summation order) from the
    operand shape, so the last bits legitimately move on some builds. A real
    chunking bug misplaces whole rows and lands far above this bound.
    """
    whole, chunked = to_host_array(whole), to_host_array(chunked)
    scale = max(float(np.abs(whole).max()), 1e-30)
    error = float(np.abs(whole - chunked).max()) / scale
    assert error < 1e-6, f"{what}: chunking moved values by {error:.3e} relative"


@devices
@pytest.mark.parametrize("interpolation", [(1, 1), (2, 2), (2, 4)])
def test_upsample_matches_probe(interpolation, device):
    s_matrix = SMatrix(
        **_VACUUM_KWARGS,
        interpolation=interpolation,
        upsample=True,
        tolerance=1e-6,
        device=device,
    )

    s_matrix_array = s_matrix.build(lazy=False)

    probe_diffraction_patterns = (
        s_matrix.dummy_probes().build(lazy=False).diffraction_patterns(max_angle=None)
    )
    diffraction_patterns = s_matrix_array.reduce().diffraction_patterns(max_angle=None)

    assert np.allclose(
        np.squeeze(to_host_array(diffraction_patterns)),
        np.squeeze(to_host_array(probe_diffraction_patterns)),
        atol=1e-5,
    )


@devices
def test_upsample_rank_one_in_vacuum(device):
    s_matrix = SMatrix(
        **_VACUUM_KWARGS,
        interpolation=(2, 2),
        upsample=True,
        tolerance=1e-6,
        device=device,
    )
    s_matrix_array = s_matrix.build(lazy=False)

    assert isinstance(s_matrix_array, CompressedSMatrixArray)
    assert s_matrix_array.rank == 1


@devices
def test_compressed_scan_default_detector(device):
    # Like every other scan(), the compressed one defaults to the flexible
    # annular detector, not to exit waves (issue #511).
    s_matrix_array = SMatrix(
        **_VACUUM_KWARGS, interpolation=(2, 2), upsample=True, device=device
    ).build(lazy=False)
    scan = CustomScan([[5.0, 5.0], [6.0, 7.0]])

    assert isinstance(s_matrix_array.scan(scan=scan), abtem.PolarMeasurements)
    assert isinstance(
        s_matrix_array.scan(scan=scan, detectors=abtem.WavesDetector()), abtem.Waves
    )


@devices
@pytest.mark.parametrize(
    "positions",
    [
        pytest.param([(2.2, 3.3), (5.0, 5.0)], id="on_grid"),
        pytest.param(
            [(2.6180339, 4.1415926), (7.7182818, 3.3025851)], id="off_grid"
        ),
    ],
)
def test_upsample_matches_multislice_no_interpolation(device, positions):
    potential = _small_potential(device=device)

    probe = Probe(energy=100e3, semiangle_cutoff=20, device=device)
    probe.grid.match(potential)

    scan = CustomScan(positions)

    probe_diffraction_patterns = probe.multislice(
        potential=potential, scan=scan, lazy=False
    ).diffraction_patterns(max_angle=50)

    s_matrix = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=1,
        upsample=True,
        tolerance=1e-6,
        max_rank=10_000,
        device=device,
    )

    diffraction_patterns = s_matrix.reduce(scan=scan, lazy=False).diffraction_patterns(
        max_angle=50
    )

    assert np.allclose(
        to_host_array(diffraction_patterns), to_host_array(probe_diffraction_patterns), atol=1e-5
    )


@devices
def test_upsample_beats_prism_at_same_interpolation(device):
    potential = _small_potential(repetitions=(2, 2, 4), device=device)

    probe = Probe(energy=100e3, semiangle_cutoff=20, device=device)
    probe.grid.match(potential)

    detector = abtem.AnnularDetector(inner=40, outer=100)
    scan = GridScan(
        start=(0, 0), end=potential.extent, sampling=probe.aperture.nyquist_sampling
    )

    reference = probe.scan(
        potential=potential, scan=scan, detectors=detector, lazy=False
    )

    prism_measurement = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        device=device,
    ).scan(scan=scan, detectors=detector, lazy=False)

    upsampled_measurement = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        device=device,
    ).scan(scan=scan, detectors=detector, lazy=False)

    prism_error = _relative_error(prism_measurement, reference)
    upsampled_error = _relative_error(upsampled_measurement, reference)

    assert upsampled_error < prism_error
    # the annular detector integrates any aliased ghost probes of the
    # interpolation as error; the band-limited interpolant must keep the
    # absolute error small, not just smaller than PRISM
    assert upsampled_error < 0.05


@devices
def test_upsample_windowed(device):
    potential = _small_potential(device=device)

    detector = abtem.AnnularDetector(inner=40, outer=100)
    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(4, 4))

    full = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        device=device,
    ).scan(scan=scan, detectors=detector, lazy=False)

    windowed = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        window_gpts=48,
        device=device,
    ).scan(scan=scan, detectors=detector, lazy=False)

    # Oracle: probe multislice. Cropping the reduced wave functions to a window
    # truncates them, and a truncation in real space is a convolution in
    # Fourier space: intensity leaks out of the bright-field disc to higher
    # angles, so the dark-field signal goes UP, not down. Measured against
    # multislice on this cell (bands 0-20 / 20-40 / 40-100 mrad):
    #
    #   window  periods  BF      20-40   ADF 40-100
    #   64/auto   2.0    1.000   0.996   1.008
    #   48        1.5    0.984   1.17    1.068
    #   32        1.0    0.947   1.67    1.081
    #   24        0.75   0.915   2.01    1.114
    #
    # ("periods" is the window in units of the interpolation period,
    # downsampled gpts / interpolation = 32.) The total intensity of the
    # windowed patterns stays below one (0.992, 0.987, 0.978), at or above the
    # multislice intensity inside the same window, so this is a redistribution
    # by the truncation, not an excess from normalisation. Cropping the full
    # reduction to 48 px accounts for +3.8% of the ADF by itself; the rest is
    # the interpolation kernel truncated to the window. Both are inherent to
    # windows narrower than the 1.75 periods the automatic window enforces
    # (SMatrix._auto_window_gpts).
    #
    # The bound is the error of the one-period (32 px) window: the 1.5-period
    # window used here must stay more accurate than that.
    probe = Probe(energy=100e3, semiangle_cutoff=20, device=device)
    probe.grid.match(potential)
    reference = to_host_array(
        probe.scan(potential=potential, scan=scan, detectors=detector, lazy=False)
    )
    windowed, full = to_host_array(windowed), to_host_array(full)

    # the full (here: automatic) window is held to the interpolation bound
    assert np.abs(full / reference - 1).max() < 0.05
    assert np.abs(windowed / reference - 1).max() < 0.085


@devices
def test_upsample_window_at_interpolation_one_is_exact(device):
    # Oracle: at interpolation 1 the expansion is complete and no compression
    # applies (SMatrix._upsample_enabled is False), so the reduction is plain
    # PRISM at interpolation 1, which equals probe multislice. A C-PRISM
    # window must not change that. It used to be passed on to the PRISM
    # reduction as its cropping window, without the sqrt(gpts / window)
    # amplitude rescaling of the compressed reduction, scaling every signal
    # by (window / gpts)^2: 0.5616 at 48 of 64 px, 0.2408 at 32 px.
    potential = _small_potential(device=device)
    detectors = [
        abtem.AnnularDetector(inner=0, outer=20),
        abtem.AnnularDetector(inner=40, outer=100),
    ]
    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(4, 4))

    probe = Probe(energy=100e3, semiangle_cutoff=20, device=device)
    probe.grid.match(potential)
    references = probe.scan(
        potential=potential, scan=scan, detectors=detectors, lazy=False
    )
    measurements = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=1,
        upsample=True,
        window_gpts=48,
        device=device,
    ).scan(scan=scan, detectors=detectors, lazy=False)

    # PRISM at interpolation 1 matches multislice to single-precision
    # round-off (see test_prism_scan_matches_probe_scan in
    # test_propagation_physics.py); 1e-4 leaves room for the summation order
    for measurement, reference in zip(measurements, references):
        measurement, reference = to_host_array(measurement), to_host_array(reference)
        np.testing.assert_allclose(measurement, reference, rtol=1e-4)


@devices
def test_upsample_window_normalization(device):
    s_matrix = SMatrix(
        **_VACUUM_KWARGS,
        interpolation=(2, 2),
        upsample=True,
        tolerance=1e-6,
        window_gpts=48,
        device=device,
    )

    diffraction_patterns = (
        s_matrix.build(lazy=False).reduce().diffraction_patterns(max_angle=None)
    )

    assert np.allclose(to_host_array(diffraction_patterns).sum(), 1.0, atol=1e-2)


@devices
@pytest.mark.parametrize("lazy", [False, True])
def test_upsample_frozen_phonons(lazy, device):
    atoms = bulk("Si", cubic=True) * (2, 2, 3)
    frozen_phonons = abtem.FrozenPhonons(atoms, num_configs=2, sigmas=0.1, seed=13)
    potential = Potential(frozen_phonons, gpts=96, num_slices=9, device=device)

    detector = abtem.AnnularDetector(inner=40, outer=100)
    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(3, 3))

    s_matrix = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        device=device,
    )

    measurement = s_matrix.scan(scan=scan, detectors=detector, lazy=lazy)

    if lazy:
        measurement = measurement.compute()

    assert measurement.shape == (3, 3)

    # Oracle: the frozen-phonon measurement is the incoherent average over the
    # configurations, ie. the mean of independent single-configuration
    # simulations of each displaced structure (iterating the FrozenPhonons
    # yields exactly those structures). The per-configuration results differ
    # by ~9% of the signal here, so dropping or duplicating a configuration,
    # or summing instead of averaging, is far outside the round-off bound.
    per_configuration = [
        to_host_array(
            SMatrix(
                potential=Potential(atoms, gpts=96, num_slices=9, device=device),
                energy=100e3,
                semiangle_cutoff=20,
                interpolation=2,
                upsample=True,
                device=device,
            ).scan(scan=scan, detectors=detector, lazy=False)
        )
        for atoms in frozen_phonons
    ]
    assert len(per_configuration) == 2
    expected = np.mean(per_configuration, axis=0)
    np.testing.assert_allclose(
        to_host_array(measurement), expected, rtol=0, atol=1e-5 * expected.max()
    )


@devices
def test_upsample_lazy_matches_eager(device):
    potential = _small_potential(device=device)

    detector = abtem.AnnularDetector(inner=40, outer=100)
    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(3, 3))

    kwargs = dict(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        device=device,
    )

    eager = SMatrix(**kwargs).scan(scan=scan, detectors=detector, lazy=False)
    lazy = SMatrix(**kwargs).scan(scan=scan, detectors=detector, lazy=True).compute()

    assert np.allclose(to_host_array(eager), to_host_array(lazy), rtol=1e-4, atol=1e-8)


@devices
def test_upsample_detectors(device):
    potential = _small_potential(device=device)

    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(2, 2))

    detectors = [
        abtem.AnnularDetector(inner=40, outer=100),
        abtem.FlexibleAnnularDetector(),
        abtem.PixelatedDetector(max_angle=100),
        abtem.WavesDetector(),
    ]

    s_matrix = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        device=device,
    )

    measurements = s_matrix.scan(scan=scan, detectors=detectors, lazy=False)

    assert len(measurements) == len(detectors)
    for measurement in measurements:
        assert measurement.shape[:2] == (2, 2)

    # Oracle: an independent method. Each detector must read the same signal
    # off the upsampled reduction as off the multislice exit waves of the same
    # probes, within the interpolation error the upsampled reduction is held
    # to above (test_upsample_beats_prism_at_same_interpolation: < 0.05).
    # Measured: annular 0.9%, pixelated 1.4%, wave intensities 1.3%, radial
    # bands 0.07-1%.
    probe = Probe(energy=100e3, semiangle_cutoff=20, device=device)
    probe.grid.match(potential)
    references = probe.scan(
        potential=potential, scan=scan, detectors=detectors, lazy=False
    )
    annular, flexible, pixelated, waves = measurements
    annular_ref, flexible_ref, pixelated_ref, waves_ref = references

    assert _relative_error(annular, annular_ref) < 0.05

    # the reduction keeps the full grid's antialias cutoff, so it has the
    # reference's 1 mrad radial bins; single bins hold a few discrete pixels
    # each, hence compare bands
    flexible, flexible_ref = to_host_array(flexible), to_host_array(flexible_ref)
    assert flexible.shape[2] == flexible_ref.shape[2]
    for inner, outer in [(0, 20), (20, 40), (40, 70)]:
        band = flexible[:, :, inner:outer].sum(axis=2)
        band_ref = flexible_ref[:, :, inner:outer].sum(axis=2)
        assert _relative_error(band, band_ref) < 0.05, (inner, outer)

    assert pixelated.shape == pixelated_ref.shape
    assert _relative_error(pixelated, pixelated_ref) < 0.05

    waves_ref = waves_ref.downsample(gpts=waves.shape[-2:])
    intensity = np.abs(to_host_array(waves)) ** 2
    intensity_ref = np.abs(to_host_array(waves_ref)) ** 2
    assert _relative_error(intensity, intensity_ref) < 0.05


# a cell of 7 x 7 unit cells at 0.1 A sampling (window (160, 160) in a downsampled
# grid of (256, 256)), and a smaller grid sampled differently along x and y with
# an explicit window; the scans take whole pixels of the downsampled grid, which
# the compressed reduction requires for its fast path
_CROPPED_WINDOWS = {
    "non-square": (
        bulk("Si", cubic=True) * (1, 1, 2),
        dict(gpts=(56, 64)),
        dict(interpolation=2, window_gpts=(24, 32)),
        (2, 4),
    ),
}


@devices
@pytest.mark.parametrize("frozen_phonons", [False, True])
@pytest.mark.parametrize("window", list(_CROPPED_WINDOWS))
def test_upsample_with_a_cropped_window_declares_the_shape_it_computes(
    window, frozen_phonons, device
):
    # A pixelated pattern is detected on the downsampled grid, but the lazy shape
    # and the allocation of a frozen-phonon ensemble follow the cropped window
    atoms, potential_kwargs, s_matrix_kwargs, scan_gpts = _CROPPED_WINDOWS[window]
    if frozen_phonons:
        atoms = abtem.FrozenPhonons(atoms, num_configs=2, sigmas=0.05, seed=1)
    potential = Potential(atoms, slice_thickness=2, device=device, **potential_kwargs)
    scan = GridScan(
        start=(0, 0),
        end=(1, 1),
        gpts=scan_gpts,
        fractional=True,
        endpoint=False,
        potential=potential,
    )
    s_matrix = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        upsample=True,
        device=device,
        **s_matrix_kwargs,
    )

    def detectors():
        return abtem.PixelatedDetector(max_angle="cutoff")

    eager = s_matrix.scan(scan=scan, detectors=detectors(), lazy=False)
    lazy = s_matrix.scan(scan=scan, detectors=detectors(), lazy=True)
    declared_shape = lazy.shape
    lazy = lazy.compute()

    assert declared_shape == lazy.shape == eager.shape
    np.testing.assert_allclose(
        to_host_array(lazy),
        to_host_array(eager),
        rtol=0,
        atol=1e-5 * np.abs(to_host_array(eager)).max(),
    )


# The cell of the cropped-window tests below: a grid sampled differently along x and
# y, a downsampled grid of (40, 40) at interpolation 2, a window of (24, 32) pixels,
# and a scan of whole pixels of both grids. Two frozen-phonon configs are enough for
# the ensemble checks to fail: one member differs from their mean by about 2e-2 of
# the maximum, against a tolerance of 1e-5. No scan axis has the length of the
# ensemble (2), so a mix-up of the axes changes a shape; 8 and 4 also differ.
_WINDOW_ATOMS = bulk("Si", cubic=True) * (1, 1, 2)
_WINDOW_FROZEN_PHONONS = dict(num_configs=2, sigmas=0.05, seed=1)


def _window_potential(atoms, device):
    return Potential(atoms, gpts=(56, 64), num_slices=6, device=device)


def _window_scan(potential):
    return GridScan(
        start=(0, 0),
        end=(1, 1),
        gpts=(8, 4),
        fractional=True,
        endpoint=False,
        potential=potential,
    )


def _window_s_matrix(potential, device, **kwargs):
    return SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        window_gpts=(24, 32),
        device=device,
        **kwargs,
    )


def _assert_close_to(measured, expected):
    measured, expected = to_host_array(measured), to_host_array(expected)
    np.testing.assert_allclose(
        measured, expected, rtol=0, atol=1e-5 * np.abs(expected).max()
    )


_WINDOW_PATTERNS = {
    "cutoff": dict(max_angle="cutoff"),
    "valid": dict(max_angle="valid"),
    "full": dict(max_angle="full"),
    "angle": dict(max_angle=60),
    "resample": dict(max_angle="cutoff", resample="uniform"),
}


@devices
@pytest.mark.parametrize("frozen_phonons", [False, True])
@pytest.mark.parametrize("downsample", [False, "cutoff"])
@pytest.mark.parametrize("pattern", list(_WINDOW_PATTERNS))
def test_upsample_with_a_cropped_window_detects_patterns_on_the_downsampled_grid(
    pattern, downsample, frozen_phonons, device
):
    # The window only crops the probe; the pattern lies on the grid of the cell,
    # at its angular sampling, as in multislice, whether it is allocated (an
    # ensemble), declared (lazy) or detected
    frozen = abtem.FrozenPhonons(_WINDOW_ATOMS, **_WINDOW_FROZEN_PHONONS)
    potential = _window_potential(frozen if frozen_phonons else _WINDOW_ATOMS, device)
    scan = _window_scan(potential)
    s_matrix = _window_s_matrix(potential, device, downsample=downsample)

    def detector():
        return abtem.PixelatedDetector(**_WINDOW_PATTERNS[pattern])

    eager = s_matrix.scan(scan=scan, detectors=detector(), lazy=False)
    lazy = s_matrix.scan(scan=scan, detectors=detector(), lazy=True)
    declared = (lazy.shape, lazy.angular_sampling)
    lazy = lazy.compute()

    assert declared == (lazy.shape, lazy.angular_sampling)
    assert eager.shape == lazy.shape
    assert eager.angular_sampling == pytest.approx(lazy.angular_sampling)
    _assert_close_to(lazy.array, eager.array)

    multislice = Probe(energy=100e3, semiangle_cutoff=20, device=device).scan(
        potential, scan=scan, detectors=detector(), lazy=False
    )
    assert eager.angular_sampling == pytest.approx(multislice.angular_sampling)
    expected_gpts = (
        s_matrix.downsampled_gpts if pattern == "full" else multislice.shape[-2:]
    )
    assert eager.shape[-2:] == tuple(expected_gpts)

    if frozen_phonons:
        statics = [
            _window_s_matrix(
                _window_potential(atoms, device), device, downsample=downsample
            ).scan(scan=scan, detectors=detector(), lazy=False)
            for atoms in frozen
        ]
        mean = np.mean([to_host_array(static.array) for static in statics], axis=0)
        _assert_close_to(eager.array, mean)


@devices
@pytest.mark.parametrize("lazy", [False, True])
def test_upsample_with_a_cropped_window_reduces_without_changing_the_ctf_it_is_given(
    lazy, device
):
    # the window (24, 32) and the period (28, 32) of the plane-wave branch of the
    # "full" pattern differ along x, on a (56, 64) grid, and the reduction matches
    # a copy of the CTF to each of them
    potential = _window_potential(_WINDOW_ATOMS, device)
    ctf = abtem.CTF(semiangle_cutoff=20, defocus=10)

    result = _window_s_matrix(potential, device, downsample=False).reduce(
        scan=_window_scan(potential),
        ctf=ctf,
        detectors=abtem.PixelatedDetector(max_angle="full"),
        lazy=lazy,
    )
    if lazy:
        result.compute()

    assert (ctf.gpts, ctf.extent, ctf.energy) == (None, None, None)


@pytest.mark.parametrize("window_gpts", [(24, 32), (16, 20)])
def test_reductions_on_different_grids_share_a_ctf_without_mixing_their_grids(
    window_gpts, monkeypatch
):
    # Two reductions of S-matrices with different windows are given one CTF, as the
    # tasks of a lazy graph are. The barrier makes each wait, when it starts to
    # evaluate the CTF, for the other to have matched it. Each then evaluates it on
    # the grid of its own window.
    import threading
    from concurrent.futures import ThreadPoolExecutor

    potential = _window_potential(_WINDOW_ATOMS, "cpu")
    built = [
        SMatrix(
            potential=potential,
            energy=100e3,
            semiangle_cutoff=20,
            interpolation=2,
            upsample=True,
            window_gpts=window,
        ).build(lazy=False)
        for window in (window_gpts, (28, 32))
    ]
    expected = [b.dummy_probes().gpts for b in built]
    assert expected[0] != expected[1]

    barrier = threading.Barrier(2, timeout=60)
    local = threading.local()
    evaluated = {}
    generate_blocks = abtem.CTF.generate_blocks

    def wrapped(self, *args, **kwargs):
        if not hasattr(local, "waited"):
            local.waited = True
            barrier.wait()
        evaluated.setdefault(threading.get_ident(), []).append(self.gpts)
        return generate_blocks(self, *args, **kwargs)

    monkeypatch.setattr(abtem.CTF, "generate_blocks", wrapped)

    ctf = abtem.CTF(semiangle_cutoff=20, defocus=10)
    scan = _window_scan(potential)

    def reduce(s_matrix):
        s_matrix.reduce(
            scan=scan, ctf=ctf, detectors=abtem.AnnularDetector(inner=0, outer=15)
        )
        return threading.get_ident()

    with ThreadPoolExecutor(2) as pool:
        idents = list(pool.map(reduce, built))

    for ident, gpts in zip(idents, expected):
        assert evaluated[ident][0] == gpts


def _run_upsample_scan(detectors, blend_angle, downsample, lazy, device):
    potential = _window_potential(_WINDOW_ATOMS, device)
    s_matrix = _window_s_matrix(
        potential, device, downsample=downsample, blend_angle=blend_angle
    )
    result = s_matrix.scan(scan=_window_scan(potential), detectors=detectors, lazy=lazy)
    return result.compute() if lazy else result


@functools.lru_cache(maxsize=None)
def _pattern_scanned_alone(blend_angle, downsample, lazy, device):
    """The pattern of the upsampled window scanned alone: it does not depend on
    the companion detector of the test, so every companion shares it."""
    detector = abtem.PixelatedDetector(max_angle="cutoff")
    return _run_upsample_scan(detector, blend_angle, downsample, lazy, device)


@devices
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("downsample", [False, "cutoff"])
@pytest.mark.parametrize(
    "companion, blend_angle",
    [
        # a detector that cannot be routed through the blended reduction, and the
        # band of an annular detector, act through the blend angle
        ("flexible", 250),
        ("flexible", 80),
        ("annular", 250),
        ("annular", 80),
        # the wave readers are not routable either and take the same unrouted
        # reduction as the flexible detector, so one blend angle covers them
        ("waves", 80),
        ("real_space", 80),
    ],
)
def test_upsample_pattern_does_not_depend_on_the_other_detectors(
    blend_angle, companion, downsample, lazy, device
):
    # Neither a detector that cannot be routed through the blended reduction, nor
    # one that reads the wave, nor the band of an annular detector changes the
    # pattern. Below the blend angle the patterns agree; 250 mrad lies beyond
    # every detected angle.
    others = {
        "flexible": abtem.FlexibleAnnularDetector,
        "waves": abtem.WavesDetector,
        "real_space": lambda: abtem.PixelatedDetector(reciprocal_space=False),
        "annular": lambda: abtem.AnnularDetector(inner=50),
    }

    alone = _pattern_scanned_alone(blend_angle, downsample, lazy, device)
    shared, _ = _run_upsample_scan(
        [abtem.PixelatedDetector(max_angle="cutoff"), others[companion]()],
        blend_angle,
        downsample,
        lazy,
        device,
    )

    assert shared.shape == alone.shape
    assert shared.angular_sampling == pytest.approx(alone.angular_sampling)
    angles = [
        np.fft.fftshift(np.fft.fftfreq(n, 1 / n)) * sampling
        for n, sampling in zip(alone.shape[-2:], alone.angular_sampling)
    ]
    inside = np.hypot(*np.meshgrid(*angles, indexing="ij")) < blend_angle
    _assert_close_to(
        to_host_array(shared.array)[..., inside],
        to_host_array(alone.array)[..., inside],
    )


_DETECTOR_LISTS = {
    # target, companion: a companion that cannot be routed through the blended
    # reduction (the wave and flexible readers), and one whose band snaps the
    # blend angle below the target's band
    "annular70+waves": (
        lambda: abtem.AnnularDetector(inner=70),
        abtem.WavesDetector,
    ),
    "annular70+flexible": (
        lambda: abtem.AnnularDetector(inner=70),
        abtem.FlexibleAnnularDetector,
    ),
    "annular50+waves": (
        lambda: abtem.AnnularDetector(inner=50),
        abtem.WavesDetector,
    ),
    "annular50-100+annular60-70": (
        lambda: abtem.AnnularDetector(inner=50, outer=100),
        lambda: abtem.AnnularDetector(inner=60, outer=70),
    ),
}


@devices
@pytest.mark.parametrize(
    "pair, window_gpts, blend_angle, reduction",
    [
        (pair, *case)
        for pair in _DETECTOR_LISTS
        for case in (
            # the scan, at the default ('auto') blend and at a blend angle set
            # on the SMatrix, on the full window and on a cropped one, and the
            # mode contraction of the full window: an unroutable companion
            # reads the plain interpolated reduction
            (None, None, "scan"),
            ((24, 32), None, "scan"),
            ((24, 32), 80, "scan"),
            ((24, 32), "aperture", "scan"),
            (None, None, "modes"),
            # a blend angle passed to reduce, which an unroutable companion
            # reads as the Fourier-weighted blend, also with a taper
            ((24, 32), 80, "reduce"),
            ((24, 32), "aperture", "reduce"),
            ((24, 32), 80, "reduce-taper"),
        )
        # at the aperture blend both bands lie above the cut, with nothing to
        # snap to
        if not (pair.startswith("annular50-100") and case[1] == "aperture")
    ]
    # the composite blend of an explicit plane-wave window adds intensities,
    # hence takes annular detectors only
    + [("annular50-100+annular60-70", (24, 32), 80, "composite")],
)
def test_upsample_detector_value_does_not_depend_on_the_other_detectors(
    pair, window_gpts, blend_angle, reduction, device
):
    # A detector reads the same value in a list as scanned alone: it is routed
    # to its branch, and the blend angle is snapped to its band, whatever the
    # other detectors of the list. The automatic blend angle of this cell is
    # 62.5 mrad, so the default blend routes the bands above it.
    target, companion = _DETECTOR_LISTS[pair]
    potential = _window_potential(bulk("Si", cubic=True) * (1, 1, 8), device)
    kwargs = {} if window_gpts is None else {"window_gpts": window_gpts}
    if blend_angle is not None and not reduction.startswith("reduce"):
        kwargs["blend_angle"] = blend_angle
    s_matrix = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        device=device,
        **kwargs,
    )
    scan = _window_scan(potential)

    if reduction == "scan":

        def measure(detectors):
            return s_matrix.scan(scan=scan, detectors=detectors, lazy=False)

    else:
        built = s_matrix.build(lazy=False)
        options = {
            "modes": {"method": "modes"},
            "composite": {"blend_window_gpts": "period"},
            "reduce": {"blend_angle": blend_angle},
            "reduce-taper": {"blend_angle": blend_angle, "blend_taper": 10.0},
        }[reduction]

        def measure(detectors):
            return built.reduce(scan=scan, detectors=detectors, **options)

    alone = measure([target()])
    shared = measure([target(), companion()])[0]

    assert shared.shape == alone.shape
    _assert_close_to(shared.array, alone.array)


@devices
def test_upsample_window_waves_propagate_on_the_full_grid(device):
    # The waves of a cropped window are propagated to the exit surface as their
    # zero-padding onto the full grid would be, then cropped back: the window's
    # own grid is not periodic, and a propagation on it would wrap the probe
    # tails around the window.
    potential = _window_potential(_WINDOW_ATOMS, device)
    built = _window_s_matrix(potential, device).build(lazy=False)
    assert built.reference_depth > 0.0
    window, gpts = tuple(built.window_gpts), tuple(built.gpts)

    rng = np.random.default_rng(3)
    # more waves than one padded batch holds, so the propagation takes several
    waves = rng.standard_normal((2, 5) + window) + 1j * rng.standard_normal(
        (2, 5) + window
    )
    xp = get_array_module(built.u)
    waves = xp.asarray(waves.astype(np.dtype(built.u.dtype)))
    padded = xp.zeros(waves.shape[:-2] + gpts, dtype=waves.dtype)
    padded[..., : window[0], : window[1]] = waves

    expected = built._to_exit_reference(padded)[..., : window[0], : window[1]]
    _assert_close_to(built._to_exit_reference(waves), expected)


@devices
def test_upsample_window_waves_follow_the_full_window(device):
    # On a cell thick enough that the probe spreads across the window between
    # the reference depth and the exit surface, the exit waves of a cropped
    # window follow the full-window waves cropped to the same pixels. The
    # remaining difference is the truncation of the window; a propagation that
    # wraps around the window triples it (1.1e-1 of the maximum intensity
    # against 3.4e-2).
    potential = _window_potential(bulk("Si", cubic=True) * (1, 1, 8), device)
    pixels = np.array([[10, 20], [28, 32], [3, 60]])
    scan = CustomScan(pixels * np.array(potential.sampling))
    kwargs = dict(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        downsample=False,
        device=device,
    )
    window = (32, 40)
    full = to_host_array(
        SMatrix(**kwargs)
        .scan(scan=scan, detectors=abtem.WavesDetector(), lazy=False)
        .array
    )
    cropped = to_host_array(
        SMatrix(window_gpts=window, **kwargs)
        .scan(scan=scan, detectors=abtem.WavesDetector(), lazy=False)
        .array
    )

    gpts = potential.gpts
    # a unit probe carries a real-space power of 1 / grid size
    scale = np.sqrt(np.prod(gpts) / np.prod(window))
    expected = (
        np.array(
            [
                full[n][
                    np.ix_(
                        (x - window[0] // 2 + np.arange(window[0])) % gpts[0],
                        (y - window[1] // 2 + np.arange(window[1])) % gpts[1],
                    )
                ]
                for n, (x, y) in enumerate(pixels)
            ]
        )
        * scale
    )

    intensity = np.abs(expected) ** 2
    error = np.abs(np.abs(cropped) ** 2 - intensity).max() / intensity.max()
    assert error < 5e-2


@devices
def test_upsample_frozen_phonon_patterns_are_the_mean_of_the_member_patterns(device):
    # next to a WavesDetector, which returns the window waves of every member, the
    # pattern of the ensemble is the mean of the patterns of the members
    frozen = abtem.FrozenPhonons(_WINDOW_ATOMS, **_WINDOW_FROZEN_PHONONS)
    potential = _window_potential(frozen, device)
    scan = _window_scan(potential)

    shared, waves = _window_s_matrix(potential, device).scan(
        scan=scan,
        detectors=[abtem.PixelatedDetector(max_angle="cutoff"), abtem.WavesDetector()],
        lazy=False,
    )

    assert waves.shape[0] == _WINDOW_FROZEN_PHONONS["num_configs"]
    members = [
        _window_s_matrix(_window_potential(atoms, device), device).scan(
            scan=scan, detectors=abtem.PixelatedDetector(max_angle="cutoff"), lazy=False
        )
        for atoms in frozen
    ]
    mean = np.mean([to_host_array(member.array) for member in members], axis=0)
    _assert_close_to(shared.array, mean)


@devices
def test_upsample_ctf_ensemble(device):
    potential = _small_potential(device=device)

    detector = abtem.AnnularDetector(inner=40, outer=100)
    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(2, 2))

    ctf = abtem.CTF(defocus=np.linspace(0, 50, 3))

    s_matrix = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        device=device,
    )

    measurement = s_matrix.scan(scan=scan, detectors=detector, ctf=ctf, lazy=False)

    assert measurement.shape == (3, 2, 2)

    # Oracle: each ensemble member is an independent simulation with that
    # member's CTF. The defocus-0 member is the aberration-free probe, ie. the
    # reduction without a CTF, and the last member is the defocus-50 probe.
    # The members differ from each other by ~14% of the signal, so a
    # misordered or misapplied ensemble is far outside the round-off bound.
    without_ctf = to_host_array(
        s_matrix.scan(scan=scan, detectors=detector, lazy=False)
    )
    defocus_50 = to_host_array(
        s_matrix.scan(
            scan=scan, detectors=detector, ctf=abtem.CTF(defocus=50), lazy=False
        )
    )
    measurement = to_host_array(measurement)
    atol = 1e-5 * without_ctf.max()
    np.testing.assert_allclose(measurement[0], without_ctf, rtol=0, atol=atol)
    np.testing.assert_allclose(measurement[2], defocus_50, rtol=0, atol=atol)
    assert np.abs(measurement[0] - measurement[2]).max() > 100 * atol


def test_upsample_downsampled_gpts_independent_of_interpolation():
    # grid arithmetic only, no array code: device-independent
    potential = _small_potential()

    downsampled_gpts = set()
    for interpolation in [(1, 1), (2, 2), (2, 4), (4, 4)]:
        s_matrix = SMatrix(
            potential=potential,
            energy=100e3,
            semiangle_cutoff=20,
            interpolation=interpolation,
            upsample=True,
        )
        downsampled_gpts.add(s_matrix.downsampled_gpts)

    assert len(downsampled_gpts) == 1


@devices
def test_upsample_aberrated_ctf_matches_probe(device):
    # the azimuthal angle convention of the reduction coefficients must match
    # polar_spatial_frequencies, ie. arctan2(ky, kx); the real-space intensity
    # of an aberrated probe is sensitive to the convention
    ctf = _aberrated_ctf()

    s_matrix = SMatrix(
        **_VACUUM_KWARGS,
        interpolation=(2, 2),
        upsample=True,
        tolerance=1e-6,
        device=device,
    )
    s_matrix_array = s_matrix.build(lazy=False)

    probe = Probe._from_ctf(
        extent=20, gpts=s_matrix_array.gpts, ctf=ctf, energy=100e3, device=device
    )
    probe_intensity = to_host_array(probe.build(lazy=False).intensity())

    upsampled_intensity = to_host_array(s_matrix_array.reduce(ctf=ctf).intensity())

    assert np.allclose(
        np.squeeze(upsampled_intensity),
        np.squeeze(probe_intensity),
        atol=1e-3 * probe_intensity.max(),
    )


@devices
def test_upsample_identical_to_prism_without_interpolation(device):
    # at an interpolation factor of (1, 1) the plane-wave expansion is complete
    # and no compression is performed, hence the upsampled scattering matrix is
    # identical to PRISM
    potential = _small_potential(device=device)

    detector = abtem.AnnularDetector(inner=40, outer=100)
    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(3, 3))

    prism_measurement = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=1,
        device=device,
    ).scan(scan=scan, detectors=detector, lazy=False)

    upsampled = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=1,
        upsample=True,
        device=device,
    )

    assert isinstance(upsampled.build(lazy=False), SMatrixArray)

    upsampled_measurement = upsampled.scan(scan=scan, detectors=detector, lazy=False)

    assert np.allclose(to_host_array(upsampled_measurement), to_host_array(prism_measurement))


@devices
def test_upsample_defocus_phase(device):
    # the propagation phase is factored out before the interpolation and added
    # back on the dense plane waves; it is a pure phase, unity for a
    # zero-thickness (vacuum) expansion and non-trivial for a real potential.
    # the exact round-trip is pinned by the vacuum and aberrated-ctf tests
    vacuum = SMatrix(
        extent=20,
        gpts=64,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        device=device,
    )
    assert np.allclose(to_host_array(vacuum._defocus_phase(vacuum.wave_vectors)), 1.0)

    thick = SMatrix(
        potential=_small_potential(device=device),
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        device=device,
    )
    phase = to_host_array(thick._defocus_phase(thick.wave_vectors))
    assert np.allclose(np.abs(phase), 1.0)
    assert not np.allclose(phase, 1.0)


def test_upsample_only_options_require_upsample():
    # constructor validation only: device-independent
    kwargs = _VACUUM_KWARGS

    with pytest.raises(ValueError, match="upsample=True"):
        SMatrix(**kwargs, interpolation=2, max_rank=64)

    with pytest.raises(ValueError, match="upsample=True"):
        SMatrix(**kwargs, interpolation=2, position_quantization=16)

    with pytest.raises(ValueError, match="upsample=True"):
        SMatrix(**kwargs, interpolation=2, window_gpts=32)


def test_upsample_kwargs_do_not_change_prism():
    # the PRISM scattering matrix and its copies are unchanged by the upsampling
    # options at their defaults. Copies pass the derived PRISM cropping window
    # back through ``window_gpts``, which must not trip its validation
    potential = _small_potential()

    s_matrix = SMatrix(
        potential=potential, energy=100e3, semiangle_cutoff=20, interpolation=2
    )

    copied = SMatrix(
        potential=potential, **s_matrix._copy_kwargs(exclude=("potential",))
    )

    assert copied.window_gpts == s_matrix.window_gpts
    assert copied.downsampled_gpts == s_matrix.downsampled_gpts
    assert not copied.upsample


@devices
def test_upsample_streamed_expansion_matches_expanded(device):
    # the streamed full-window reduction never materializes the expanded
    # scattering matrix; it must agree with the expanded reduction to floating
    # point precision for on-grid scans, off-grid positions and aberrated CTFs
    potential = _small_potential(device=device)

    s_matrix = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        tolerance=1e-4,
        device=device,
    )
    s_matrix_array = s_matrix.build(lazy=False)

    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(4, 3))
    detector = abtem.PixelatedDetector(max_angle=None)

    expanded = to_host_array(s_matrix_array.reduce(scan=scan, detectors=detector))

    for max_batch_expansion in (7, 10_000):
        streamed = to_host_array(
            s_matrix_array.reduce(
                scan=scan, detectors=detector, max_batch_expansion=max_batch_expansion
            )
        )
        assert np.allclose(streamed, expanded, atol=1e-5 * expanded.max())

    positions = CustomScan(np.array([[1.234, 2.345], [3.001, 0.777]]))
    expanded = to_host_array(s_matrix_array.reduce(scan=positions, detectors=detector))
    streamed = to_host_array(
        s_matrix_array.reduce(
            scan=positions, detectors=detector, max_batch_expansion=33
        )
    )
    assert np.allclose(streamed, expanded, atol=1e-5 * expanded.max())

    ctf = abtem.CTF(semiangle_cutoff=20, defocus=50, Cs=1e5)
    expanded = to_host_array(s_matrix_array.reduce(scan=scan, detectors=detector, ctf=ctf))
    streamed = to_host_array(
        s_matrix_array.reduce(
            scan=scan, detectors=detector, ctf=ctf, max_batch_expansion=50
        )
    )
    assert np.allclose(streamed, expanded, atol=1e-5 * expanded.max())


@devices
def test_upsample_streamed_expansion_through_s_matrix(device):
    # the constructor argument streams the one-shot scan without changing the
    # result, both eagerly and lazily
    potential = _small_potential(device=device)
    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(3, 3))
    detector = abtem.PixelatedDetector(max_angle=None)
    kwargs = dict(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        tolerance=1e-4,
        device=device,
    )

    expanded = to_host_array(SMatrix(**kwargs).scan(scan=scan, detectors=detector, lazy=False))
    streamed = to_host_array(
        SMatrix(**kwargs, max_batch_expansion=41).scan(
            scan=scan, detectors=detector, lazy=False
        )
    )
    assert np.allclose(streamed, expanded, atol=1e-5 * expanded.max())

    lazy_streamed = to_host_array(
        SMatrix(**kwargs, max_batch_expansion=41)
        .scan(scan=scan, detectors=detector, lazy=True)
        .compute()
    )
    assert np.allclose(lazy_streamed, expanded, atol=1e-5 * expanded.max())


def test_upsample_streamed_expansion_validation():
    # constructor and reduction validation only: device-independent
    kwargs = _VACUUM_KWARGS

    with pytest.raises(ValueError, match="upsample=True"):
        SMatrix(**kwargs, interpolation=2, max_batch_expansion=8)

    with pytest.raises(ValueError, match="window_gpts"):
        SMatrix(
            **kwargs,
            interpolation=2,
            upsample=True,
            window_gpts=32,
            max_batch_expansion=8,
        )

    # a window covering the full grid is no window, hence compatible with the
    # streamed expansion (copies pass the derived window back through here)
    s_matrix = SMatrix(
        **kwargs, interpolation=2, upsample=True, max_batch_expansion=8
    )
    copied = SMatrix(**s_matrix._copy_kwargs(exclude=("potential",)))
    assert copied.max_batch_expansion == 8
    assert copied.window_gpts == s_matrix.window_gpts



@devices
def test_upsample_cropped_window_ignores_max_batch_expansion(device):
    # a cropped window contracts the modes and has no expansion to stream, so
    # max_batch_expansion is ignored there, also when it is set on the SMatrix
    # and the automatic window happens to be cropped, and whichever blend is
    # requested; it used to raise in those cases
    potential = _small_potential(gpts=128, repetitions=(4, 4, 1), device=device)
    kwargs = dict(
        potential=potential,
        energy=200e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        tolerance=1e-2,
        device=device,
    )
    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(4, 4))
    detector = abtem.AnnularDetector(inner=0, outer=25)

    s_matrix = SMatrix(**kwargs, max_batch_expansion=8)
    assert tuple(s_matrix.window_gpts) != tuple(s_matrix.downsampled_gpts)
    built = s_matrix.build(lazy=False)
    for blend_angle in (None, 0.0, 30.0):
        expected = to_host_array(
            built.reduce(
                scan=scan,
                detectors=detector,
                blend_angle=blend_angle,
                max_batch_expansion="auto",
            )
        )
        # the value set on the SMatrix, then the value passed to reduce
        for max_batch_expansion in (None, 8):
            measured = to_host_array(
                built.reduce(
                    scan=scan,
                    detectors=detector,
                    blend_angle=blend_angle,
                    max_batch_expansion=max_batch_expansion,
                )
            )
            np.testing.assert_array_equal(measured, expected)


@devices
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_upsample_honours_the_precision_config(precision, device):
    # the compression and every array it derives follow config['precision'].
    # The expanded scattering matrix is the trap: its wave vectors multiply
    # into the plane-wave coefficients, so a wider dtype there silently
    # promotes the whole reduction and doubles its memory
    complex_dtype = np.dtype(f"complex{2 * int(precision[5:])}")
    real_dtype = np.dtype(precision)

    with abtem.config.set({"precision": precision}):
        s_matrix = SMatrix(
            potential=_small_potential(device=device),
            energy=100e3,
            semiangle_cutoff=20,
            interpolation=2,
            upsample=True,
            tolerance=1e-3,
            device=device,
        )
        assert s_matrix.wave_vectors.dtype == real_dtype

        built = s_matrix.build(lazy=False)
        assert built.u.dtype == complex_dtype
        assert built.vh_dense.dtype == complex_dtype
        assert built.wave_vectors.dtype == real_dtype

        expanded = built._expanded_s_matrix_array()
        assert expanded.array.dtype == complex_dtype
        scan = GridScan(start=(0, 0), end=s_matrix.extent, gpts=(3, 3))
        coefficients = expanded._calculate_positions_coefficients(scan)
        assert coefficients.dtype == complex_dtype

        waves = built.reduce(scan=scan, detectors=abtem.WavesDetector())
        assert waves.array.dtype == complex_dtype


@devices
def test_upsample_singular_values_spectrum(device):
    # the full spectrum is kept for choosing the tolerance and is sorted in
    # descending order. The retained modes are NOT the leading singular vectors
    # — the row space of the built beams is retained whole so that the
    # plane-wave branch is exact — so their amplitudes track the spectrum
    # without reproducing it, and carry no more energy than the optimal
    # subspace of the same size.
    potential = _small_potential(device=device)
    s_matrix_array = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        tolerance=1e-2,
        device=device,
    ).build(lazy=False)

    singular_values = to_host_array(s_matrix_array.singular_values)
    sigma = to_host_array(s_matrix_array.sigma)
    rank = s_matrix_array.rank

    assert len(singular_values) >= rank
    assert np.all(np.diff(singular_values) <= 0)
    assert np.all(np.diff(sigma) <= 0)
    assert np.isclose(sigma[0], singular_values[0], rtol=1e-3)

    optimal = float((singular_values[:rank] ** 2).sum())
    assert float((sigma**2).sum()) <= optimal * (1.0 + 1e-5)
    assert float((sigma**2).sum()) >= optimal * 0.99
    # every mode above the tolerance is retained; the rank exceeds that count
    # because the built beams' row space is kept whole
    assert rank >= int((singular_values >= 1e-2 * singular_values[0]).sum())


@devices
def test_upsample_modes_reduction_matches_expand(device):
    # the full-window mode contraction (the GPU path) must match the expanded
    # reduction to floating point precision, for commensurate, incommensurate
    # and off-grid positions, aberrated CTFs, and the complex wave functions
    potential = _small_potential(device=device)
    s_matrix_array = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        tolerance=1e-4,
        device=device,
    ).build(lazy=False)
    detector = abtem.PixelatedDetector(max_angle=None)

    scans = [
        GridScan(start=(0, 0), end=potential.extent, gpts=(3, 3)),
        GridScan(start=(0.3, 0.11), end=(9.1, 8.7), gpts=(2, 3)),
        CustomScan(np.array([[1.234, 2.345], [3.001, 0.777]])),
    ]
    for scan in scans:
        expanded = to_host_array(
            s_matrix_array.reduce(scan=scan, detectors=detector, method="expand")
        )
        modes = to_host_array(
            s_matrix_array.reduce(scan=scan, detectors=detector, method="modes")
        )
        assert np.allclose(modes, expanded, atol=1e-4 * expanded.max())

    ctf = abtem.CTF(semiangle_cutoff=20, defocus=50, Cs=1e5)
    expanded = to_host_array(
        s_matrix_array.reduce(
            scan=scans[0], detectors=detector, ctf=ctf, method="expand"
        )
    )
    modes = to_host_array(
        s_matrix_array.reduce(
            scan=scans[0], detectors=detector, ctf=ctf, method="modes"
        )
    )
    assert np.allclose(modes, expanded, atol=1e-4 * expanded.max())

    # complex waves in the absolute frame (registration must match, not just
    # the intensities)
    expanded = to_host_array(
        s_matrix_array.reduce(
            scan=(5.15, 4.85), detectors=abtem.WavesDetector(), method="expand"
        )
    )
    modes = to_host_array(
        s_matrix_array.reduce(
            scan=(5.15, 4.85), detectors=abtem.WavesDetector(), method="modes"
        )
    )
    assert np.allclose(modes, expanded, atol=1e-4 * np.abs(expanded).max())


@devices
def test_upsample_batched_windowed_reduction_matches_loop(device):
    # the vectorized (GPU) windowed contraction is exactly the per-position
    # loop. On the GPU ``_reduce_to_waves`` dispatches to the batched
    # implementation, so this also pins that dispatch
    potential = _small_potential(device=device)
    s_matrix_array = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        tolerance=1e-4,
        window_gpts=24,
        device=device,
    ).build(lazy=False)

    xp = get_array_module(s_matrix_array._u)

    ctf = abtem.CTF(semiangle_cutoff=20, energy=100e3)
    values = s_matrix_array._coefficient_values(
        s_matrix_array._calculate_ctf_coefficients(ctf)
    )
    # both operands carry the mode axis FIRST, the layout the modes are stored
    # in, so neither needs a transposed copy
    kernel = s_matrix_array._window_kernel(values, np.zeros(2))
    u_windows = xp.asarray(s_matrix_array._u)
    assert kernel.shape[0] == u_windows.shape[0] == s_matrix_array.rank
    snapped = xp.asarray([[0, 0], [3, 45], [40, 2], [46, 47], [11, 30]])

    loop = s_matrix_array._reduce_to_waves(u_windows, snapped, kernel)
    batched = s_matrix_array._reduce_to_waves_batched(u_windows, snapped, kernel)
    assert np.allclose(to_host_array(loop), to_host_array(batched))


def test_upsample_reduction_method_validation():
    # reduction argument validation only: device-independent
    potential = _small_potential()
    kwargs = dict(potential=potential, energy=100e3, semiangle_cutoff=20,
                  interpolation=2, upsample=True, tolerance=1e-3)
    full = SMatrix(**kwargs).build(lazy=False)
    windowed = SMatrix(**kwargs, window_gpts=24).build(lazy=False)
    detector = abtem.PixelatedDetector(max_angle=None)

    with pytest.raises(ValueError, match="method"):
        full.reduce(detectors=detector, method="bogus")
    with pytest.raises(ValueError, match="window_gpts"):
        windowed.reduce(detectors=detector, method="expand")
    with pytest.raises(ValueError, match="modes"):
        full.reduce(detectors=detector, method="modes", max_batch_expansion=16)


@devices
def test_upsample_lattice_reduction_matches_general(device):
    # the lattice (commensurate-scan) reduction must reproduce the general
    # windowed reduction for tiling scans, partial regions and fractional
    # scan origins, and must decline scans it cannot represent
    potential = _small_potential(device=device)
    s_matrix_array = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        tolerance=1e-4,
        window_gpts=24,
        device=device,
    ).build(lazy=False)

    detector = abtem.PixelatedDetector(max_angle=None)
    extent = potential.extent
    sampling = s_matrix_array.sampling[0]

    scans = [
        GridScan(start=(0, 0), end=extent, gpts=(16, 16)),  # tiles the grid
        GridScan(  # partial region, still a whole-pixel step
            start=(extent[0] * 4 / 64, extent[1] * 8 / 64),
            end=(extent[0] * 24 / 64, extent[1] * 28 / 64),
            gpts=(5, 5),
        ),
        GridScan(  # fractional origin, applied as a sub-pixel kernel shift
            start=(sampling * 0.3, sampling * 0.3),
            end=(sampling * 32.3, sampling * 32.3),
            gpts=(8, 8),
        ),
    ]

    original = CompressedSMatrixArray._lattice_geometry
    try:
        for scan in scans:
            assert original(s_matrix_array, scan) is not None
            fast = to_host_array(s_matrix_array.reduce(scan=scan, detectors=detector))

            CompressedSMatrixArray._lattice_geometry = (
                lambda self, scan, warn=False: None
            )
            general = to_host_array(s_matrix_array.reduce(scan=scan, detectors=detector))
            CompressedSMatrixArray._lattice_geometry = original

            assert np.allclose(fast, general, atol=1e-5 * general.max())
    finally:
        CompressedSMatrixArray._lattice_geometry = original

    # scans whose step is not a whole number of pixels fall back and warn
    incommensurate = GridScan(start=(0, 0), end=extent, gpts=(12, 12))
    assert s_matrix_array._lattice_geometry(incommensurate) is None
    with pytest.warns(UserWarning, match="whole number of pixels"):
        s_matrix_array._lattice_geometry(incommensurate, warn=True)


@devices
def test_upsample_blend_angle(device):
    # blending switches to the plane-wave (PRISM) reduction of the built beams
    # above the blend angle; 'auto' resolves it from the aliasing limit of the
    # interpolation. The beams are referenced to the middle of the specimen,
    # which centres the tilt spectrum, hence the limit is
    # extent / (interpolation * thickness) — twice the uncentred one.
    # thick enough that the centred limit still falls inside the simulated
    # angular range, where blending is not a no-op
    potential = _small_potential(repetitions=(2, 2, 16), device=device)
    thickness = potential.thickness

    s_matrix = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        tolerance=1e-4,
        blend_angle="auto",
        device=device,
    )
    expected = 1e3 * min(
        extent / (interpolation * thickness)
        for extent, interpolation in zip(s_matrix.extent, s_matrix.interpolation)
    )
    assert np.isclose(s_matrix._resolved_blend_angle(), expected)
    # centring the tilt spectrum is what buys the factor of two
    uncentred = 1e3 * min(
        extent / (2 * interpolation * thickness)
        for extent, interpolation in zip(s_matrix.extent, s_matrix.interpolation)
    )
    assert np.isclose(expected, 2 * uncentred)

    s_matrix_array = s_matrix.build(lazy=False)
    assert np.isclose(s_matrix_array.blend_angle, expected)

    detector = abtem.PixelatedDetector(max_angle=None)
    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(4, 4))

    blended = to_host_array(
        s_matrix_array.reduce(scan=scan, detectors=detector, blend_angle=expected)
    )
    unblended = to_host_array(
        s_matrix_array.reduce(scan=scan, detectors=detector, blend_angle=0)
    )
    plain = to_host_array(
        SMatrix(
            potential=potential, energy=100e3, semiangle_cutoff=20,
            interpolation=2, upsample=True, tolerance=1e-4, blend_angle=0,
            device=device,
        ).build(lazy=False).reduce(scan=scan, detectors=detector)
    )
    assert expected < 1e3 * min(s_matrix_array.dummy_probes().cutoff_angles)

    # disabling recovers the plain interpolated reduction exactly
    assert np.allclose(unblended, plain, atol=1e-6 * plain.max())
    # the default blend acts through the detector routing; a full diffraction
    # pattern is not routable, hence the default reduction is the plain
    # interpolated one and Fourier blending must be requested explicitly
    default = to_host_array(s_matrix_array.reduce(scan=scan, detectors=detector))
    assert np.allclose(default, plain, atol=1e-6 * plain.max())
    # blending changes the high-angle content but not the total intensity much
    assert not np.allclose(blended, plain, atol=1e-6 * plain.max())
    assert np.isclose(blended.sum(), plain.sum(), rtol=0.05)

    # a blend angle beyond the maximum simulated angle is a no-op
    very_high = to_host_array(
        s_matrix_array.reduce(scan=scan, detectors=detector, blend_angle=1e4)
    )
    assert np.allclose(very_high, plain, atol=1e-6 * plain.max())

    with pytest.raises(ValueError, match="upsample=True"):
        SMatrix(extent=20, gpts=128, energy=100e3, semiangle_cutoff=20,
                interpolation=2, blend_angle=10.0)


@devices
def test_upsample_blend_aperture_and_clamp(device):
    # 'aperture' weights the blend by the probe-forming aperture; 'auto' clamps
    # to the aperture edge (with a warning) when the aliasing angle falls inside
    # the bright-field disk, where blending would import the periodized ghosts
    potential = _small_potential(repetitions=(2, 2, 6), device=device)

    kwargs = dict(potential=potential, energy=100e3, semiangle_cutoff=20,
                  interpolation=2, upsample=True, tolerance=1e-4, device=device)
    s_matrix_array = SMatrix(**kwargs, blend_angle="aperture").build(lazy=False)
    assert s_matrix_array.blend_angle == "aperture"

    detector = abtem.PixelatedDetector(max_angle=None)
    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(4, 4))
    # a full diffraction pattern is not routable, hence the Fourier-weighted
    # blend must be requested explicitly in the reduction
    blended = to_host_array(
        s_matrix_array.reduce(scan=scan, detectors=detector, blend_angle="aperture")
    )
    plain = to_host_array(
        s_matrix_array.reduce(scan=scan, detectors=detector, blend_angle=0)
    )
    assert not np.allclose(blended, plain, atol=1e-6 * plain.max())
    assert np.isclose(blended.sum(), plain.sum(), rtol=0.05)

    # a thick specimen at a large factor pushes the aliasing angle inside the
    # disk: 'auto' must clamp to the aperture and warn
    thick = _small_potential(repetitions=(2, 2, 48), device=device)
    s_matrix = SMatrix(potential=thick, energy=100e3, semiangle_cutoff=20,
                       interpolation=4, upsample=True, blend_angle="auto",
                       device=device)
    with pytest.warns(UserWarning, match="aliased"):
        resolved = s_matrix._resolved_blend_angle()
    assert resolved == "aperture"


@devices
def test_upsample_composite_blend(device):
    # the composite blend reduces the interpolated branch on the full window and
    # the plane-wave branch on one period of its periodized wave functions,
    # adding the detected intensities; it requires window-independent detectors
    potential = _small_potential(repetitions=(2, 2, 6), device=device)
    s_matrix_array = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        tolerance=1e-4,
        blend_angle="auto",
        device=device,
    ).build(lazy=False)

    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(4, 4))
    detectors = [
        abtem.AnnularDetector(inner=0, outer=15),
        abtem.AnnularDetector(inner=30, outer=60),
    ]

    # explicit blend angle between the two detectors, so the first stays the
    # interpolated reduction and the second becomes the plane-wave branch
    composite = s_matrix_array.scan(
        scan=scan, detectors=detectors, blend_angle=25.0,
        blend_window_gpts="period",
    )
    plain = s_matrix_array.scan(scan=scan, detectors=detectors, blend_angle=0)

    # below the blend angle the composite is the interpolated reduction
    assert np.allclose(to_host_array(composite[0]), to_host_array(plain[0]), rtol=0.02)
    # the high-angle branch changes the dark-field values
    assert not np.allclose(to_host_array(composite[1]), to_host_array(plain[1]), rtol=0.02)
    assert np.all(to_host_array(composite[1]) >= 0)

    with pytest.raises(NotImplementedError, match="intensity"):
        s_matrix_array.scan(
            scan=scan,
            detectors=abtem.PixelatedDetector(max_angle=None),
            blend_angle=25.0,
            blend_window_gpts="period",
        )


@devices
def test_upsample_lattice_detection_chunking(device):
    # the lattice row block is sized for the matrix products, but the blend and
    # the detectors transform what it produces, so they walk the block in
    # smaller chunks; the chunking must not change any measured value
    potential = _small_potential(repetitions=(2, 2, 6), device=device)
    kwargs = dict(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        tolerance=1e-4,
        window_gpts=32,
        device=device,
    )
    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(16, 16))
    detectors = [
        abtem.AnnularDetector(inner=0, outer=15),
        abtem.AnnularDetector(inner=30, outer=60),
    ]

    for blend in (None, "auto"):
        s_matrix_array = SMatrix(**kwargs, blend_angle=blend).build(lazy=False)
        assert s_matrix_array._lattice_geometry(scan) is not None

        whole = s_matrix_array.scan(scan=scan, detectors=detectors)

        # one scan row per detection chunk, the whole scan per row block
        s_matrix_array._REDUCE_BATCH_BYTES = (
            scan.gpts[1] * int(np.prod(s_matrix_array.window_gpts)) * 8
        )
        chunked = s_matrix_array.scan(scan=scan, detectors=detectors)

        for a, b in zip(whole, chunked):
            _assert_chunking_unchanged(a, b, f"blend={blend}")


def test_upsample_blend_snapping():
    # snapping the blend angle onto a detector boundary is pure angular
    # arithmetic: device-independent. Only a band that straddles the blend
    # angle is snapped, to its own inner boundary; a band wholly below or
    # above keeps the blend angle. The cut is on the angular grid, so a
    # boundary snapped to is its grid angle
    from abtem.core.energy import to_grid_angle as g
    from abtem.prism.s_matrix import CompressedSMatrixArray as C

    bright = abtem.AnnularDetector(inner=0, outer=15)
    middle = abtem.AnnularDetector(inner=21, outer=50)
    outer = abtem.AnnularDetector(inner=50, outer=90)
    assert C._snapped_blend_angle(37.5, middle) == pytest.approx(g(21.0))  # straddles
    assert C._snapped_blend_angle(60.0, outer) == pytest.approx(g(50.0))  # straddles
    assert C._snapped_blend_angle(37.5, bright) == 37.5  # wholly below
    assert C._snapped_blend_angle(60.0, middle) == 60.0  # wholly below
    assert C._snapped_blend_angle(37.5, outer) == 37.5  # wholly above
    assert C._snapped_blend_angle(50.0, middle) == 50.0  # outer edge at the cut
    assert C._snapped_blend_angle(10.0, abtem.AnnularDetector(inner=0)) == 10.0
    detector = abtem.AnnularDetector(inner=5)
    assert C._snapped_blend_angle(10.0, detector) == pytest.approx(g(5.0))
    assert C._snapped_blend_angle("aperture", middle) == "aperture"
    assert C._snapped_blend_angle(None, middle) is None

    # an offset detector's boundaries are the bounds of the angles it covers,
    # widened by |offset| plus the rounding margin on the grid: here [15, 56]
    # paraxially
    offset_detector = abtem.SegmentedDetector(
        nbins_radial=1, nbins_azimuthal=4, inner=21, outer=50, offset=(3, 4)
    )
    low = g(16.0) - 1.0
    assert C._snapped_blend_angle(30.0, offset_detector, margin=1.0) == (
        pytest.approx(low)
    )
    assert C._snapped_blend_angle(53.0, offset_detector, margin=1.0) == (
        pytest.approx(low)
    )
    assert C._snapped_blend_angle(60.0, offset_detector, margin=1.0) == 60.0


@devices
def test_upsample_blend_snaps_to_detector_boundary(device):
    # above the blend angle the composite reduction is the plane-wave branch
    # alone, which is the PRISM algorithm exactly. A band straddling the blend
    # angle would mix the branches, so the angle is snapped down to a boundary
    # and cut sharply there; every band then lies wholly on one side.
    detectors = [
        abtem.AnnularDetector(inner=0, outer=15),
        abtem.AnnularDetector(inner=21, outer=50),
        abtem.AnnularDetector(inner=50, outer=90),
    ]

    potential = _small_potential(repetitions=(2, 2, 6), device=device)
    kwargs = dict(potential=potential, energy=100e3, semiangle_cutoff=20,
                  interpolation=2, device=device)
    prism = SMatrix(**kwargs).build(lazy=False)
    compressed = SMatrix(**kwargs, upsample=True, tolerance=1e-3,
                         window_gpts=int(prism.window_gpts[0]) * 2).build(lazy=False)

    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(4, 4))
    composite = compressed.scan(scan=scan, detectors=detectors, blend_angle=37.5,
                                blend_window_gpts="period")
    reference = prism.scan(scan=scan, detectors=detectors)

    # snapped to 21 mrad: both dark-field bands sit above it and must be PRISM
    for a, b in zip(composite[1:], reference[1:]):
        assert np.allclose(to_host_array(a), to_host_array(b), rtol=1e-4, atol=1e-9)
    # the bright field is below it and is the interpolated reduction
    assert not np.allclose(
        to_host_array(composite[0]), to_host_array(reference[0]), rtol=1e-4
    )


def test_upsample_blend_snaps_to_the_grid_angle_of_an_exact_boundary():
    # with exact angles a band starts at 1e3 * sin(inner / 1e3) on the grid, below
    # inner: snapping the cut to inner itself leaves the grid ring between the two
    # in the interpolated branch. The ring at r is in the band for inner = r + 0.06
    potential = _small_potential(repetitions=(2, 2, 6))
    kwargs = dict(
        potential=potential, energy=100e3, semiangle_cutoff=20, interpolation=2
    )
    prism = SMatrix(**kwargs).build(lazy=False)
    compressed = SMatrix(
        **kwargs,
        upsample=True,
        tolerance=1e-3,
        window_gpts=int(prism.window_gpts[0]) * 2,
    ).build(lazy=False)

    window = prism.window_gpts
    q = [np.fft.fftfreq(n, d) for n, d in zip(window, prism.sampling)]
    radii = np.hypot(q[0][:, None], q[1][None]).ravel() * prism.wavelength * 1e3
    ring = radii[np.argmin(np.abs(radii - 90.0))]
    detectors = [abtem.AnnularDetector(inner=ring + 0.06, outer=100)]

    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(4, 4))
    with abtem.config.set({"angles": "exact"}):
        composite = compressed.scan(
            scan=scan, detectors=detectors, blend_angle=95.0, blend_window_gpts="period"
        )
        reference = prism.scan(scan=scan, detectors=detectors)
    assert np.allclose(
        to_host_array(composite), to_host_array(reference), rtol=1e-4, atol=1e-9
    )


@devices
def test_upsample_plane_wave_branch_is_prism(device):
    # the plane-wave branch reduced on one interpolation period must BE the
    # PRISM reduction, at any tolerance: the compression retains the row space
    # of the built beams whole rather than by singular value. The comparison is
    # of diffracted intensities: the compressed waves are referenced to a depth
    # inside the specimen and propagated back to the exit surface on the padded
    # grid, which a wave function would see and an intensity in q does not
    potential = _small_potential(repetitions=(2, 2, 6), device=device)
    kwargs = dict(potential=potential, energy=100e3, semiangle_cutoff=20,
                  interpolation=2, device=device)
    prism = SMatrix(**kwargs).build(lazy=False)
    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(4, 4))
    detector = abtem.FlexibleAnnularDetector()
    expected = to_host_array(prism.reduce(scan=scan, detectors=detector))

    for tolerance in (1e-1, 1e-2, 1e-3):
        compressed = SMatrix(**kwargs, upsample=True, tolerance=tolerance,
                             window_gpts=int(prism.window_gpts[0])).build(lazy=False)
        # a vanishing blend angle leaves the plane-wave branch alone
        branch = to_host_array(
            compressed.reduce(scan=scan, detectors=detector, blend_angle=1e-6)
        )
        error = np.abs(branch - expected).max() / np.abs(expected).max()
        assert error < 1e-4, f"tolerance {tolerance}: {error}"


@devices
def test_upsample_blend_taper_routing(device):
    # with a taper, a narrow band overlapping [cut - taper, cut] reads a convex
    # combination of the two branch intensities — the angular density is then
    # continuous across the cut — while bands clear of the zone stay pure
    potential = _small_potential(repetitions=(2, 2, 6), device=device)
    built = SMatrix(
        potential=potential, energy=100e3, semiangle_cutoff=20,
        interpolation=2, upsample=True, tolerance=1e-4, device=device,
    ).build(lazy=False)

    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(4, 4))
    cut, taper = 40.0, 8.0
    rings = [
        abtem.AnnularDetector(inner=24, outer=32),   # below the zone -> low
        abtem.AnnularDetector(inner=34, outer=40),   # inside the zone -> taper
        abtem.AnnularDetector(inner=40, outer=48),   # above the cut -> high
    ]

    tapered = built.scan(scan=scan, detectors=rings, blend_angle=cut,
                         blend_taper=taper)
    sharp = built.scan(scan=scan, detectors=rings, blend_angle=cut)

    # outside the zone the taper changes nothing
    assert np.allclose(to_host_array(tapered[0]), to_host_array(sharp[0]), rtol=1e-5)
    assert np.allclose(to_host_array(tapered[2]), to_host_array(sharp[2]), rtol=1e-5)

    # each ring reads the same scanned alone: a band wholly below the cut is not
    # snapped to its own outer edge, which would put it inside the taper
    for ring, value in zip(rings, tapered):
        alone = built.scan(
            scan=scan, detectors=ring, blend_angle=cut, blend_taper=taper
        )
        assert np.allclose(to_host_array(alone), to_host_array(value), rtol=1e-5)

    # inside the zone the value lies between the two pure branches
    low = to_host_array(built.scan(scan=scan, detectors=rings[1], blend_angle=0))
    high = to_host_array(
        built._with_window(
            tuple(-(-g // i) for g, i in zip(built.gpts, built._interpolation))
        )._reduce(
            scan=scan,
            detectors=rings[1],
            blend_angle=cut - taper,
            _blend_component="high",
            _blend_taper=0.0,
        )
    )
    lower = np.minimum(low, high) * (1 - 1e-4) - 1e-12
    upper = np.maximum(low, high) * (1 + 1e-4) + 1e-12
    assert np.all(to_host_array(tapered[1]) >= lower)
    assert np.all(to_host_array(tapered[1]) <= upper)
    assert not np.allclose(to_host_array(tapered[1]), to_host_array(sharp[1]), rtol=1e-5)


@devices
def test_upsample_lattice_product_chunking(device):
    # at small scan steps the lattice reduction's per-offset product tensor is
    # large; it is processed in row chunks within the batch budget, which must
    # not change any value — including at step 2, where the sub-step groups
    # hold half the window each
    potential = _small_potential(repetitions=(2, 2, 6), device=device)
    built = SMatrix(
        potential=potential, energy=100e3, semiangle_cutoff=20,
        interpolation=2, upsample=True, tolerance=1e-3, window_gpts=32,
        device=device,
    ).build(lazy=False)

    detector = abtem.PixelatedDetector(max_angle=None)
    for scan_gpts in (32, 16):  # steps 2 and 4 on the 64 grid
        scan = GridScan(start=(0, 0), end=potential.extent,
                        gpts=(scan_gpts, scan_gpts))
        assert built._lattice_geometry(scan) is not None

        whole = to_host_array(built.reduce(scan=scan, detectors=detector))
        built._REDUCE_BATCH_BYTES = 65536  # a few product rows per chunk
        chunked = to_host_array(built.reduce(scan=scan, detectors=detector))
        del built._REDUCE_BATCH_BYTES

        _assert_chunking_unchanged(whole, chunked, f"scan {scan_gpts}")


@devices
def test_commensurate_scan(device):
    # GridScan.commensurate steps a whole number of pixels of the grid the
    # scattering matrix is reduced on, snapping the request to a divisor of
    # the span, so the lattice reduction always engages
    potential = _small_potential(repetitions=(2, 2, 3), device=device)  # 96 -> 64
    s_matrix = SMatrix(potential=potential, energy=100e3, semiangle_cutoff=20,
                       interpolation=2, upsample=True, tolerance=1e-3,
                       window_gpts=32, device=device)
    built = s_matrix.build(lazy=False)
    assert built.gpts == (64, 64)

    for source in (potential, s_matrix, built):
        scan = GridScan.commensurate(source, gpts=16)
        assert scan.gpts == (16, 16)
        assert np.allclose(scan.end, potential.extent)
        assert built._lattice_geometry(scan) is not None

    # 64 / 13 is not whole: snapped to the nearest divisor step (4 -> 16 gpts)
    assert GridScan.commensurate(built, gpts=13).gpts == (16, 16)

    # a requested sampling snaps to the nearest whole-pixel step
    sampled = GridScan.commensurate(built, sampling=potential.extent[0] / 16.4)
    assert sampled.gpts == (16, 16)

    # a sub-region with a fractional span: the end moves onto the lattice
    sub = GridScan.commensurate(built, gpts=4, start=(1.234, 1.234),
                                end=(1.234 + 3.03, 1.234 + 3.03))
    pixels = np.asarray(sub.get_positions()) / (potential.extent[0] / 64)
    steps = np.diff(pixels[:, 0, 0])
    assert np.allclose(steps, np.round(steps), atol=1e-3)
    assert built._lattice_geometry(sub) is not None

    with pytest.raises(ValueError):
        GridScan.commensurate(built)
    with pytest.raises(ValueError):
        GridScan.commensurate(built, gpts=8, sampling=1.0)


@devices
def test_upsample_pixelated_detector_is_stitched(device):
    # a pixelated detector straddles the blend angle by construction, so the
    # pattern is stitched on the full angular grid: the interpolated reduction
    # below the cut, the plane-wave (PRISM) reduction scattered onto its
    # lattice pixels at and above it — exact, with zeros in between
    from abtem.prism.s_matrix import _FullGridPixelatedDetector

    potential = _small_potential(repetitions=(2, 2, 6), device=device)
    kwargs = dict(potential=potential, energy=100e3, semiangle_cutoff=20,
                  interpolation=2, device=device)
    prism = SMatrix(**kwargs).build(lazy=False)
    built = SMatrix(**kwargs, upsample=True, tolerance=1e-4,
                    window_gpts=32).build(lazy=False)

    scan = GridScan.commensurate(built, gpts=4)
    detector = abtem.PixelatedDetector(max_angle=None)
    cut = 40.0
    assert built._routing_side(cut, detector) == "pattern"

    stitched = built.reduce(scan=scan, detectors=detector, blend_angle=cut)
    stitched_array = to_host_array(stitched)
    assert stitched_array.shape[-2:] == tuple(built.gpts)
    assert np.allclose(stitched_array.sum((-2, -1)), 1.0, atol=0.05)

    reference = prism.reduce(scan=scan, detectors=detector)
    reference_array = to_host_array(reference)
    factor = int(round(reference.angular_sampling[0]
                       / stitched.angular_sampling[0]))
    size, period = built.gpts[0], reference_array.shape[-1]
    index = size // 2 + factor * (np.arange(period) - period // 2)
    coarse = (np.arange(period) - period // 2) * reference.angular_sampling[0]
    above = np.hypot(coarse[:, None], coarse[None, :]) >= cut

    lattice_pixels = stitched_array[..., index[:, None], index[None, :]]
    error = (np.abs(lattice_pixels - reference_array)[..., above].max()
             / reference_array[..., above].max())
    assert error < 1e-3

    fine = (np.arange(size) - size // 2) * stitched.angular_sampling[0]
    theta = np.hypot(fine[:, None], fine[None, :])
    off_lattice = np.ones((size, size), bool)
    off_lattice[np.ix_(index, index)] = False
    assert np.abs(stitched_array[..., off_lattice & (theta >= cut)]).max() == 0.0

    # below the cut the stitched pattern is the interpolated reduction,
    # detected on the padded grid
    padded = _FullGridPixelatedDetector(detector, tuple(built.gpts))
    plain = built.reduce(scan=scan, detectors=padded, blend_angle=0.0)
    assert plain.angular_sampling == stitched.angular_sampling
    below = theta < cut
    assert np.allclose(to_host_array(plain)[..., below], stitched_array[..., below])


@devices
def test_upsample_pixelated_patterns_use_the_simulation_grid(device):
    # a windowed reduction detects diffraction patterns on the full
    # simulation grid whatever the blend angle covers: the window is an
    # internal accuracy device, and its coarser reciprocal sampling is not
    # one the user asked for. A detector collecting entirely below the cut
    # used to return window-grid patterns instead, which cannot be binned
    # onto a multislice comparison.
    potential = _small_potential(repetitions=(2, 2, 6), device=device)
    built = SMatrix(
        potential=potential, energy=100e3, semiangle_cutoff=20,
        interpolation=2, upsample=True, tolerance=1e-4, window_gpts=32,
        device=device,
    ).build(lazy=False)
    assert tuple(built.window_gpts) != tuple(built.gpts)

    scan = GridScan.commensurate(built, gpts=4)
    reference = built._with_window(tuple(built.gpts)).reduce(
        scan=scan, detectors=abtem.PixelatedDetector(max_angle=None))

    cut = 60.0
    for max_angle in (None, 30.0):  # below the cut, and straddling it
        detector = abtem.PixelatedDetector(max_angle=max_angle)
        assert built._routing_side(cut, detector) == "pattern"
        patterns = built.reduce(scan=scan, detectors=detector, blend_angle=cut)
        assert np.allclose(patterns.angular_sampling,
                           reference.angular_sampling)

    # nothing lies above a cut beyond the detected angles, so the pattern is
    # the interpolated branch alone — on the simulation grid all the same
    beyond = built.reduce(scan=scan, detectors=abtem.PixelatedDetector(),
                          blend_angle=1e4)
    assert np.allclose(beyond.angular_sampling, reference.angular_sampling)


def test_upsample_offset_detectors_route_on_the_angles_they_cover():
    # an offset region is an annulus about its offset centre, so it covers
    # [max(inner - r, 0), outer + r] about k = 0, r = |offset| plus a pixel of
    # the one-period window for the offset's nearest-pixel rounding; routing
    # reads the band from those bounds, not from inner/outer alone
    potential = _small_potential(repetitions=(2, 2, 6))
    built = SMatrix(
        potential=potential, energy=100e3, semiangle_cutoff=20,
        interpolation=2, upsample=True, tolerance=1e-4, window_gpts=32,
    ).build(lazy=False)

    cut = 60.0
    offset = (3.0, 4.0)  # |offset| = 5 mrad
    r = 5.0 + built._offset_rounding_margin

    def side(detector):
        return built._routing_side(cut, detector)

    # wholly below / above the cut, with or without an offset
    below = abtem.AnnularDetector(inner=0, outer=cut - r - 1, offset=offset)
    above = abtem.AnnularDetector(inner=cut + r + 1, outer=150, offset=offset)
    assert side(below) == "low"
    assert side(above) == "high"
    assert (
        side(
            abtem.SegmentedDetector(
                nbins_radial=1,
                nbins_azimuthal=4,
                inner=cut + r + 1,
                outer=150,
                offset=offset,
            )
        )
        == "high"
    )
    # outer <= cut, but the offset region reaches across it
    assert side(abtem.AnnularDetector(inner=0, outer=cut - 1, offset=offset)) is None
    assert side(abtem.AnnularDetector(inner=0, outer=cut - 1)) == "low"
    # inner >= cut, but the offset region reaches below it
    assert side(abtem.AnnularDetector(inner=cut + 1, outer=150, offset=offset)) is None
    # a q-sweep of disks is not an angular band
    assert side(abtem.SpectralAnnularDetector(outer=5.0, q_max=cut - 20)) is None

    # snapping puts the cut on the covered bounds of an offset detector: a
    # blend angle inside them moves to the covered inner bound, one beyond
    # them stays
    # (on the angular grid, where the cut is)
    from abtem.core.energy import to_grid_angle

    detector = abtem.AnnularDetector(inner=20, outer=40, offset=offset)
    margin = built._offset_rounding_margin
    assert built._snapped_blend_angle(40, detector, margin) == pytest.approx(
        to_grid_angle(20 - 5.0) - margin
    )
    assert built._snapped_blend_angle(40 + r + 1, detector, margin) == 40 + r + 1


def _defocus_mean_reference(built, scan, detector, defoci, **kwargs):
    # the mean over the members, each reduced with its own single-defocus CTF
    return np.mean(
        [
            to_host_array(
                built.reduce(
                    scan=scan,
                    detectors=detector,
                    ctf=abtem.CTF(semiangle_cutoff=20, defocus=defocus),
                    **kwargs,
                )
            )
            for defocus in defoci
        ],
        axis=0,
    )


@devices
@pytest.mark.parametrize("lazy", [False, True])
def test_upsample_averages_a_ctf_ensemble(lazy, device):
    # 4 defoci and a 3 x 5 scan
    potential = _small_potential(device=device)
    s_matrix = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        device=device,
    )
    detector = abtem.AnnularDetector(inner=40, outer=100)
    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(3, 5), endpoint=False)
    ctf = abtem.CTF(
        semiangle_cutoff=20, defocus=uniform(-20, 20, 4, ensemble_mean=True)
    )

    expected = _defocus_mean_reference(
        s_matrix.build(lazy=False), scan, detector, ctf.defocus.values
    )
    measured = to_host_array(
        s_matrix.reduce(scan=scan, detectors=detector, ctf=ctf, lazy=lazy).compute()
    )

    assert measured.shape == expected.shape
    np.testing.assert_allclose(
        measured, expected, rtol=0, atol=1e-5 * np.abs(expected).max()
    )


@devices
@pytest.mark.parametrize(
    "kwargs",
    [{"method": "expand"}, {"method": "modes"}, {"blend_angle": 10}],
    ids=["expand", "modes", "blend"],
)
def test_compressed_reduce_averages_a_ctf_ensemble_by_every_method(kwargs, device):
    potential = _small_potential(device=device)
    built = SMatrix(
        potential=potential,
        energy=100e3,
        semiangle_cutoff=20,
        interpolation=2,
        upsample=True,
        device=device,
    ).build(lazy=False)
    detector = abtem.AnnularDetector(inner=40, outer=100)
    # 3 defoci against a 2 x 4 scan, whole pixels of the grid for the blend
    scan = GridScan(start=(0, 0), end=potential.extent, gpts=(2, 4), endpoint=False)
    ctf = abtem.CTF(
        semiangle_cutoff=20, defocus=uniform(-20, 20, 3, ensemble_mean=True)
    )

    expected = _defocus_mean_reference(
        built, scan, detector, ctf.defocus.values, **kwargs
    )
    measured = to_host_array(
        built.reduce(scan=scan, detectors=detector, ctf=ctf, **kwargs)
    )

    assert measured.shape == expected.shape
    np.testing.assert_allclose(
        measured, expected, rtol=0, atol=1e-5 * np.abs(expected).max()
    )


# The patterns of a cropped window are detected on the downsampled grid (40, 40),
# every other detector reads the window (24, 32); the batch size of a reduction
# follows the grid its detectors read, and the tests below record it.
_DETECTED_GRIDS = [
    pytest.param(abtem.PixelatedDetector(max_angle="cutoff"), (40, 40), id="pattern"),
    pytest.param(abtem.AnnularDetector(inner=40, outer=100), (24, 32), id="annular"),
]


@devices
@pytest.mark.parametrize(
    "detector, grid, blend_angle",
    [
        # an annular detector is reduced on the window by an unblended reduction
        # only: the default blend reduces it on the one-period window as well
        (abtem.PixelatedDetector(max_angle="cutoff"), (40, 40), "auto"),
        (abtem.PixelatedDetector(max_angle="cutoff"), (40, 40), 0),
        (abtem.AnnularDetector(inner=40, outer=100), (24, 32), 0),
    ],
    ids=["pattern-blended", "pattern", "annular"],
)
def test_cropped_window_batch_size_counts_the_grid_the_detector_reads(
    detector, grid, blend_angle, device, monkeypatch
):
    import abtem.core.chunks as chunks

    sized = []
    validate_chunks = chunks.validate_chunks

    def record(shape, *args, **kwargs):
        sized.append(tuple(shape))
        return validate_chunks(shape, *args, **kwargs)

    monkeypatch.setattr(chunks, "validate_chunks", record)
    potential = _window_potential(_WINDOW_ATOMS, device)
    built = _window_s_matrix(potential, device).build(lazy=False)
    assert built.gpts == (40, 40) and built.window_gpts == (24, 32)
    scan = CustomScan([[1.0, 1.5], [2.5, 3.0], [4.0, 0.5]])

    built.reduce(scan=scan, detectors=detector, blend_angle=blend_angle)

    other = ({(40, 40), (24, 32)} - {grid}).pop()
    assert (len(scan),) + grid in sized
    assert (len(scan),) + other not in sized


@devices
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("detector, grid", _DETECTED_GRIDS)
def test_cropped_window_lattice_batches_count_the_grid_the_detector_reads(
    detector, grid, precision, device, monkeypatch
):
    # a budget of 50000 bytes holds 2 rows of the 4 scan columns on the window
    # (4 * 24 * 32 * 8 = 24576 bytes per row) but only 1 on the full grid
    # (4 * 40 * 40 * 8 = 51200 bytes per row); at double precision an element is 16
    # bytes, not 8, and the rows are half as many
    itemsize = {"float32": 8, "float64": 16}[precision]
    with abtem.config.set({"precision": precision}):
        potential = _window_potential(_WINDOW_ATOMS, device)
        built = _window_s_matrix(potential, device).build(lazy=False)
        monkeypatch.setattr(CompressedSMatrixArray, "_REDUCE_BATCH_BYTES", 50000)
        rows = []
        share = Waves._share_diffraction_pattern_fft

        def record(self, *args, **kwargs):
            rows.append(self.array.shape[-4])
            return share(self, *args, **kwargs)

        monkeypatch.setattr(Waves, "_share_diffraction_pattern_fft", record)

        built.reduce(scan=_window_scan(potential), detectors=detector, blend_angle=0)

    assert max(rows) == max(1, 50000 // (4 * int(np.prod(grid)) * itemsize))


@devices
def test_dummy_probes_keep_the_built_band_limit_with_supplied_metadata(device):
    # the metadata of the matched ensemble of a multi-energy reduction is supplied
    # by the caller: the private seam, as no public output depends on it
    s_matrix = _window_s_matrix(_window_potential(_WINDOW_ATOMS, device), device)
    assert s_matrix._built_metadata

    probes = s_matrix.dummy_probes(metadata={"label": "supplied"})

    assert probes.metadata["label"] == "supplied"
    assert probes.metadata["antialias_sampling"] == s_matrix.sampling
    assert probes.cutoff_angles == pytest.approx(s_matrix.dummy_probes().cutoff_angles)


def test_compressed_auto_reduction_batch_follows_the_chunk_size_of_the_device(
    monkeypatch,
):
    """CPU only: the device label is set by hand and the reduction stops once the
    batch size is chosen."""
    s_matrix_array = SMatrix(
        **_VACUUM_KWARGS, interpolation=(2, 2), upsample=True
    ).build(lazy=False)
    monkeypatch.setattr(s_matrix_array, "_device", "gpu")
    scan = CustomScan(np.random.default_rng(0).uniform(2, 18, (200, 2)))

    class BatchSizeChosen(Exception):
        pass

    batches = []
    validate_chunks = abtem.core.chunks.validate_chunks

    def spy(*args, **kwargs):
        batches.append(validate_chunks(*args, **kwargs)[0][0])
        raise BatchSizeChosen

    monkeypatch.setattr("abtem.core.chunks.validate_chunks", spy)
    window_bytes = 8 * int(np.prod(s_matrix_array.window_gpts))
    with abtem.config.set(
        {"dask.chunk-size": "100 MB", "dask.chunk-size-gpu": f"{7 * window_bytes} B"}
    ):
        with pytest.raises(BatchSizeChosen):
            s_matrix_array.reduce(scan=scan)

    assert batches == [7]


@devices
def test_a_window_view_keeps_the_expansion_batch(device):
    # the view was built without max_batch_expansion, so it fell back to 'auto'
    potential = _window_potential(_WINDOW_ATOMS, device)
    built = _window_s_matrix(potential, device).build(lazy=False)
    built._max_batch_expansion = 7

    view = built._with_window(tuple(built.gpts))

    assert view.max_batch_expansion == 7


# The batches of the lattice and streamed reductions hold as many rows as fit a byte
# budget, counting the real size of an element: 8 bytes of complex64 at single
# precision and 16 of complex128 at double. They counted 8 whatever the precision, so
# at double precision a batch held twice its budget.
_ITEMSIZE = {"float32": 8, "float64": 16}


@devices
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_mode_contraction_batches_count_the_size_of_an_element(
    precision, device, monkeypatch
):
    # the windows are contracted with the kernel in batches of positions: K = 3
    # modes, 16 pixels, so a position takes 3 * 16 * itemsize bytes and a budget of
    # four positions at single precision holds only two at double precision
    from abtem.prism.s_matrix import CompressedSMatrixArray

    num_modes, num_pixels, num_positions = 3, 16, 10
    with abtem.config.set({"precision": precision}):
        built = _window_s_matrix(_window_potential(_WINDOW_ATOMS, device), device)
        built = built.build(lazy=False)
        xp = built._xp
        dtype = built._complex_dtype
        assert np.dtype(dtype).itemsize == _ITEMSIZE[precision]

        rng = np.random.default_rng(0)
        fields = xp.asarray(
            (rng.random((num_modes, 6, 6)) + 1j * rng.random((num_modes, 6, 6))).astype(
                dtype
            )
        )
        kernel = xp.asarray(
            (rng.random((num_modes, 4, 4)) + 1j * rng.random((num_modes, 4, 4))).astype(
                dtype
            )
        )
        flat_indices = xp.asarray(rng.integers(0, 36, (num_positions, 4, 4)))

        monkeypatch.setattr(
            CompressedSMatrixArray,
            "_REDUCE_BATCH_BYTES",
            4 * num_modes * num_pixels * 8,
        )
        batches = []
        row_batch_size = CompressedSMatrixArray._row_batch_size

        def record(self, elements_per_row, dtype, budget_bytes):
            batches.append(row_batch_size(self, elements_per_row, dtype, budget_bytes))
            return batches[-1]

        monkeypatch.setattr(CompressedSMatrixArray, "_row_batch_size", record)
        waves = built._contract_modes_batched(
            fields, flat_indices, kernel, gather_kernel=False
        )

    assert batches == [4 * 8 // _ITEMSIZE[precision]]
    gathered = np.asarray(
        to_host_array(fields).reshape(num_modes, -1)[:, to_host_array(flat_indices)]
    )
    expected = np.einsum(
        "kpw,kw->pw",
        gathered.reshape(num_modes, num_positions, -1),
        to_host_array(kernel).reshape(num_modes, -1),
    )
    np.testing.assert_allclose(
        to_host_array(waves).reshape(num_positions, -1),
        expected,
        rtol=1e-5 if precision == "float32" else 1e-12,
    )


@devices
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_lattice_reduction_batches_count_the_size_of_an_element(
    precision, device, monkeypatch
):
    # a window block of the lattice reduction and the scan rows of a block and of a
    # detection pass are all counted in bytes of the element of the reduced waves
    import sys

    from abtem.prism.s_matrix import CompressedSMatrixArray

    budget = 50000
    calls = []
    row_batch_size = CompressedSMatrixArray._row_batch_size

    def record(self, elements_per_row, dtype, budget_bytes):
        rows = row_batch_size(self, elements_per_row, dtype, budget_bytes)
        calls.append(
            (
                sys._getframe(1).f_code.co_name,
                elements_per_row,
                dtype,
                budget_bytes,
                rows,
            )
        )
        return rows

    monkeypatch.setattr(CompressedSMatrixArray, "_row_batch_size", record)
    monkeypatch.setattr(CompressedSMatrixArray, "_REDUCE_BATCH_BYTES", budget)
    with abtem.config.set({"precision": precision}):
        potential = _window_potential(_WINDOW_ATOMS, device)
        built = _window_s_matrix(potential, device).build(lazy=False)
        built.reduce(
            scan=_window_scan(potential),
            detectors=abtem.PixelatedDetector(max_angle="cutoff"),
            blend_angle=0,
        )

    callers = {caller for caller, *_ in calls}
    assert callers == {
        "_lattice_waves_block",
        "_lattice_batch_reduce_to_measurements",
    }
    # the row blocks and the detection passes of the batch reduction
    assert sum(c[0] == "_lattice_batch_reduce_to_measurements" for c in calls) >= 2
    for _, elements_per_row, dtype, budget_bytes, rows in calls:
        assert np.dtype(dtype).itemsize == _ITEMSIZE[precision]
        assert rows == max(1, budget_bytes // (elements_per_row * _ITEMSIZE[precision]))
