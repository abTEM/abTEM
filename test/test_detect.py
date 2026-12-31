import ase
import ase.build
import hypothesis.strategies as st
import numpy as np
import pytest
import strategies as abtem_st
from hypothesis import assume, given
from utils import (
    devices,
    float64_devices,
    gpu,
    lazy_params,
    skip_float64_on_single_precision_arrays,
    to_host_array,
)

import abtem
from abtem.array import ArrayObject
from abtem.core.axes import ScanAxis
from abtem.core.backend import asnumpy, copy_to_device
from abtem.detectors import _gpts_and_sampling_from_obj
from abtem.measurements import Images, RealSpaceLineProfiles


@given(data=st.data())
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize(
    "detector",
    [
        abtem_st.segmented_detector,
        abtem_st.flexible_annular_detector,
        abtem_st.pixelated_detector,
        abtem_st.waves_detector,
    ],
)
def test_detect(data, detector, lazy):
    waves = data.draw(abtem_st.waves(lazy=lazy, device="cpu"))
    detector = data.draw(detector())
    assume(all(waves._gpts_within_angle(min(detector.angular_limits(waves)))))
    assume(min(waves.cutoff_angles) > 1.0)

    measurement = detector.detect(waves).compute()

    # The _out_* methods describe each output of a multi-output detector.
    assert measurement.ensemble_shape == waves.ensemble_shape
    assert measurement.dtype == detector._out_dtype(waves)[0]
    assert measurement.base_shape == detector._out_base_shape(waves)[0]
    assert type(measurement) is detector._out_type(waves)[0]
    assert measurement.base_axes_metadata == detector._out_base_axes_metadata(waves)[0]

    if detector.to_cpu:
        assert measurement.device == "cpu"


def test_radial_sensitivity():
    """A radially varying detector sensitivity weights the diffraction pattern by
    ``w(alpha)`` before integration. Verify against a manually computed ground truth and
    that uniform sensitivity reproduces the unweighted detector."""
    from abtem.detectors import RadialSensitivity

    probe = abtem.Probe(energy=100e3, semiangle_cutoff=20, extent=20, gpts=256)

    def value(measurement):
        if measurement.is_lazy:
            measurement = measurement.compute()
        return np.asarray(measurement.array)

    # Manual ground truth from the raw diffraction pattern.
    dp = value(
        probe.build(lazy=False).diffraction_patterns(
            max_angle="full", parity="same", fftshift=False
        )
    )
    sampling = probe.build(lazy=False).angular_sampling
    freqs = [np.fft.fftfreq(256, 1 / (s * 256)) for s in sampling]
    kx, ky = np.meshgrid(*freqs, indexing="ij")
    alpha = np.sqrt(kx**2 + ky**2)
    mask = alpha < 20
    manual = (dp * mask * (alpha / 20.0)).sum()

    # Detection with a sensitivity goes through detect's eager and lazy
    # (map_blocks) paths; the checks after this loop do not detect lazy waves.
    for lazy in (False, True):
        waves = probe.build(lazy=lazy)

        plain = value(abtem.AnnularDetector(inner=0, outer=20).detect(waves))
        unit = value(
            abtem.AnnularDetector(
                inner=0, outer=20, sensitivity=lambda a: np.ones_like(a)
            ).detect(waves)
        )
        assert np.allclose(plain, unit), f"lazy={lazy}"

        linear = value(
            abtem.AnnularDetector(
                inner=0, outer=20, sensitivity=lambda a: a / 20.0
            ).detect(waves)
        )
        # Down-weighting with w(alpha) <= 1 must reduce the signal.
        assert linear < plain, f"lazy={lazy}"
        assert np.isclose(manual, linear, rtol=1e-4), f"lazy={lazy}"

        # The (angles, values) lookup form matches the equivalent callable.
        lookup = value(
            abtem.AnnularDetector(
                inner=0, outer=20, sensitivity=([0, 10, 20], [0.0, 0.5, 1.0])
            ).detect(waves)
        )
        assert np.isclose(lookup, linear, rtol=1e-4), f"lazy={lazy}"

        # The FlexibleAnnularDetector weights per-pixel before binning, so
        # integrating its polar bins reproduces the sensitivity-weighted annular
        # detector.
        flexible = abtem.FlexibleAnnularDetector(
            step_size=0.5, inner=0, outer=20, sensitivity=lambda a: a / 20.0
        ).detect(waves)
        flexible_img = value(flexible.integrate_radial(0, 20))
        assert np.isclose(flexible_img, linear, rtol=2e-2), f"lazy={lazy}"

    # The sensitivity survives a copy (and thus ensemble partitioning).
    detector = abtem.AnnularDetector(
        inner=0, outer=20, sensitivity=([0, 10, 20], [0.0, 0.5, 1.0])
    )
    assert detector.copy().sensitivity == detector.sensitivity

    # AnnularDetector.get_detector_region is the singular efficiency map [%]: a binary
    # 0/100 mask without a sensitivity, a sensitivity-weighted map with one.
    reference = probe.build(lazy=False)
    binary = abtem.AnnularDetector(inner=0, outer=40).get_detector_region(reference)
    assert set(np.unique(binary.array)) <= {0.0, 100.0}
    assert binary.metadata["label"] == "Detector efficiency"
    assert binary.metadata["units"] == "%"
    weighted = abtem.AnnularDetector(
        inner=0, outer=40, sensitivity=lambda a: a / 40.0
    ).get_detector_region(reference)
    assert weighted.array.max() <= 100.0 + 1e-4
    assert weighted.array.sum() < binary.array.sum()

    # FlexibleAnnularDetector exposes the plural get_detector_regions; with a sensitivity
    # the polar bins hold the efficiency [%] at each radial bin center, reflecting the
    # sensitivity profile (here linearly increasing from 0 to 100 %).
    flex = abtem.FlexibleAnnularDetector(
        step_size=1.0, inner=0, outer=40, sensitivity=lambda a: a / 40.0
    )
    regions = flex.get_detector_regions(reference)
    assert regions.metadata["label"] == "Detector efficiency"
    assert regions.metadata["units"] == "%"
    centers = 0 + (np.arange(regions.shape[-2]) + 0.5) * 1.0
    assert np.allclose(regions.array[:, 0], centers / 40.0 * 100.0)
    # The plain (unweighted) regions are integer labels with the original metadata.
    plain_regions = abtem.FlexibleAnnularDetector(
        step_size=1.0, inner=0, outer=40
    ).get_detector_regions(reference)
    assert plain_regions.metadata["label"] == "detector regions"

    # The plural get_detector_regions keeps working on the annular detector, as it did
    # before the sensitivity was added.
    annular_regions = abtem.AnnularDetector(inner=0, outer=40).get_detector_regions(
        reference
    )
    assert annular_regions.metadata["label"] == "detector regions"

    # Conversely, the singular get_detector_region is not available on multi-region
    # detectors; it guides the user to the plural get_detector_regions.
    with pytest.raises(NotImplementedError, match="get_detector_regions"):
        abtem.FlexibleAnnularDetector(inner=0, outer=40).get_detector_region(reference)
    with pytest.raises(NotImplementedError, match="get_detector_regions"):
        abtem.SegmentedDetector(
            nbins_radial=2, nbins_azimuthal=4, inner=0, outer=40
        ).get_detector_region(reference)

    # A measured (angles, values) curve whose angles fall outside [inner, outer] is
    # rejected with a descriptive error.
    with pytest.raises(ValueError, match="outside the detector integration range"):
        abtem.AnnularDetector(
            inner=20, outer=60, sensitivity=([0, 30, 80], [0.0, 1.0, 0.5])
        ).detect(reference)

    # A callable producing negative weights over the range is rejected.
    with pytest.raises(ValueError, match="negative weights"):
        abtem.AnnularDetector(
            inner=0, outer=40, sensitivity=lambda a: a - 20.0
        ).detect(reference)

    # Sensitivities greater than 1 are unphysical and rejected, both as a measured
    # curve (at construction) and as a callable (when the range is known).
    with pytest.raises(ValueError, match=r"within \[0, 1\]"):
        RadialSensitivity(([0, 10, 20], [0.0, 0.5, 1.5]))
    with pytest.raises(ValueError, match="greater than 1"):
        abtem.AnnularDetector(
            inner=0, outer=100, sensitivity=lambda a: a / 50.0
        ).detect(reference)

    # A non-increasing measured curve is rejected.
    with pytest.raises(ValueError, match="strictly increasing"):
        RadialSensitivity(([0, 50, 40], [1.0, 0.5, 0.2]))

    # show() of an annular detector with a sensitivity renders a continuous efficiency
    # gradient (many distinct values), not a single flat region color.
    eff = abtem.AnnularDetector(
        inner=40, outer=100, sensitivity=lambda a: a / 100.0
    ).get_detector_region(reference)
    inside = eff.array[eff.array > 0]
    assert np.unique(np.round(inside, 2)).size > 50
    assert inside.max() <= 100.0 + 1e-4


def _sensitivity_probe(device):
    return abtem.Probe(
        energy=100e3, semiangle_cutoff=20, extent=20, gpts=256, device=device
    )


def _hand_region(gpts, sampling, inner, outer, sensitivity, shift=(0, 0)):
    """The sensitivity-weighted annular region on a grid in unshifted FFT layout, by
    hand in float64. The detector centre is displaced by ``shift`` pixels (the
    detectors round an offset to whole pixels)."""
    freqs = [np.fft.fftfreq(n, 1 / (s * n)) for n, s in zip(gpts, sampling)]
    kx, ky = np.meshgrid(*freqs, indexing="ij")
    alpha = np.sqrt(
        (kx - shift[0] * sampling[0]) ** 2 + (ky - shift[1] * sampling[1]) ** 2
    )
    return np.where((alpha >= inner) & (alpha < outer), sensitivity(alpha), 0.0)


def _hand_weighted_signal(waves, inner, outer, sensitivity, shift=(0, 0)):
    """The sensitivity-weighted annular signal of ``waves``, summed by hand in float64
    from the raw diffraction pattern."""
    dp = to_host_array(
        waves.diffraction_patterns(max_angle="full", parity="same", fftshift=False)
    ).astype(np.float64)
    region = _hand_region(
        dp.shape[-2:], waves.angular_sampling, inner, outer, sensitivity, shift
    )
    return float((dp * region).sum())


@devices
@lazy_params
@pytest.mark.parametrize("offset", [(0.0, 0.0), (5.0, -3.0)])
def test_radial_sensitivity_agrees_between_detectors(device, lazy, offset):
    # The sensitivity is a function of the angle from the detector centre, offset
    # included, for every radial detector. Reference: a float64 sum by hand.
    inner, outer = 20.0, 80.0

    def sensitivity(alpha):
        return (100.0 - alpha) / 80.0

    waves = _sensitivity_probe(device).build(lazy=False)
    shift = tuple(int(round(o / s)) for o, s in zip(offset, waves.angular_sampling))
    expected = _hand_weighted_signal(waves, inner, outer, sensitivity, shift)

    # The same signal with the weights centred on the optical axis, which an offset
    # detector must not use.
    axis_centred = _hand_weighted_signal(waves, inner, outer, sensitivity, (0, 0))
    if offset != (0.0, 0.0):
        assert not np.isclose(expected, axis_centred, rtol=1e-2)

    waves = _sensitivity_probe(device).build(lazy=lazy)
    annular = abtem.AnnularDetector(
        inner=inner, outer=outer, offset=offset, sensitivity=sensitivity
    )
    segmented = abtem.SegmentedDetector(
        nbins_radial=3,
        nbins_azimuthal=4,
        inner=inner,
        outer=outer,
        offset=offset,
        sensitivity=sensitivity,
    )

    assert np.isclose(to_host_array(annular.detect(waves)).sum(), expected, rtol=2e-4)
    assert np.isclose(to_host_array(segmented.detect(waves)).sum(), expected, rtol=2e-4)

    if offset == (0.0, 0.0):
        flexible = abtem.FlexibleAnnularDetector(
            step_size=5.0, inner=inner, outer=outer, sensitivity=sensitivity
        )
        assert np.isclose(
            to_host_array(flexible.detect(waves)).sum(), expected, rtol=2e-4
        )


@devices
@pytest.mark.parametrize("offset", [(0.0, 0.0), (5.0, -3.0)])
def test_radial_sensitivity_detector_region_follows_the_offset(device, offset):
    # AnnularDetector.get_detector_region is the efficiency [%] the detector applies,
    # centred on the (whole-pixel) offset detector centre.
    inner, outer = 20.0, 80.0

    def sensitivity(alpha):
        return (100.0 - alpha) / 80.0

    waves = _sensitivity_probe(device).build(lazy=False)
    shift = tuple(int(round(o / s)) for o, s in zip(offset, waves.angular_sampling))
    gpts, sampling, _, _ = _gpts_and_sampling_from_obj(waves)
    region = _hand_region(gpts, sampling, inner, outer, sensitivity, shift)

    detector = abtem.AnnularDetector(
        inner=inner, outer=outer, offset=offset, sensitivity=sensitivity
    )
    shown = to_host_array(detector.get_detector_region(waves, fftshift=False))
    assert np.allclose(shown, region * 100.0, atol=1e-3)


@pytest.mark.parametrize("order", [("float64", "float32"), ("float32", "float64")])
def test_radial_sensitivity_follows_the_configured_precision(order):
    # The weight map is cached per grid; the cache must not hand a float64 map to
    # float32 patterns (or the reverse), which would widen the measurement.
    from abtem.measurements import _radial_weight_map

    def sensitivity(alpha):
        return alpha / 40.0

    expected_dtype = {"float32": np.float32, "float64": np.float64}
    detectors = (
        abtem.AnnularDetector(inner=0, outer=20, sensitivity=sensitivity),
        abtem.FlexibleAnnularDetector(
            step_size=1.0, inner=0, outer=20, sensitivity=sensitivity
        ),
        abtem.SegmentedDetector(
            nbins_radial=2,
            nbins_azimuthal=4,
            inner=0,
            outer=20,
            sensitivity=sensitivity,
        ),
    )

    for precision in order:
        with abtem.config.set({"precision": precision}):
            waves = _sensitivity_probe("cpu").build(lazy=False)
            for detector in detectors:
                measurement = detector.detect(waves)
                assert measurement.array.dtype == expected_dtype[precision], (
                    type(detector).__name__,
                    precision,
                )

            weights = _radial_weight_map(
                (64, 64), [1.0, 1.0], abtem.RadialSensitivity(sensitivity)
            )
            assert weights.dtype == expected_dtype[precision]
            # The map is shared between callers, so it is read-only.
            assert not weights.flags.writeable


def test_detector_show_crops_to_outer_angle():
    """show() crops the view to a small margin above the outer angle instead of the full
    (often much larger) sampling-limited angle, for a tighter default visualization."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # The waves are sampled to a much higher angle than the detector's outer limit.
    probe = abtem.Probe(sampling=0.05, extent=20, energy=80e3, semiangle_cutoff=20)
    assert min(probe.build(lazy=False).cutoff_angles) > 200

    for detector in (
        abtem.AnnularDetector(inner=40, outer=100),
        abtem.AnnularDetector(inner=40, outer=100, sensitivity=lambda a: a / 100.0),
        abtem.FlexibleAnnularDetector(step_size=5, inner=40, outer=100),
        abtem.SegmentedDetector(nbins_radial=2, nbins_azimuthal=4, inner=40, outer=100),
        abtem.SegmentedDetector(
            nbins_radial=2,
            nbins_azimuthal=4,
            inner=40,
            outer=100,
            offset=(10.0, 0.0),
            sensitivity=lambda a: a / 150.0,
        ),
    ):
        detector.show(probe)
        xlim = plt.gcf().axes[0].get_xlim()
        # Cropped to ~outer * 1.2 = 120 mrad, well below the ~278 mrad sampling limit.
        assert max(abs(x) for x in xlim) < 160
        plt.close("all")


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize(
    "extent,gpts",
    [
        ((5.0, 6.0), (50, 60)),  # rectangular cell
        ((5.0, 5.0), (50, 50)),  # square cell
    ],
)
def test_pixelated_detector_resample_uniform(lazy, extent, gpts):
    """Test that PixelatedDetector with resample='uniform' works for rectangular
    and square cells, both lazy and eager. Regression test for GitHub issue #165.

    The bug caused a shape mismatch (ValueError) during compute() because the
    pre-allocated measurement array shape did not match the actual interpolated
    diffraction pattern shape for non-square grids.
    """
    from ase import Atoms

    atoms = Atoms("Si", positions=[(0, 0, 0)], cell=[extent[0], extent[1], 4.0], pbc=True)
    potential = abtem.Potential(atoms, gpts=gpts, slice_thickness=2.0)
    probe = abtem.Probe(
        energy=100e3,
        semiangle_cutoff=10,
        extent=potential.extent,
        gpts=potential.gpts,
    )
    detector = abtem.PixelatedDetector(max_angle=30, resample="uniform")

    waves = probe.build(lazy=lazy)
    measurement = waves.multislice(potential, detectors=detector)

    if lazy:
        measurement = measurement.compute()

    # Verify the predicted shape matches the actual array shape.
    expected_shape = detector._out_base_shape(probe.build(lazy=False))
    assert measurement.base_shape == expected_shape[0]

    # Verify sampling is uniform (equal in both dimensions).
    sampling = measurement.sampling
    assert np.isclose(sampling[0], sampling[1]), (
        f"Sampling should be uniform but got {sampling}"
    )


def test_measurement_detectors_default_to_cpu():
    """Every detector producing a measurement returns it on the host by
    default.

    SegmentedDetector used to default to ``to_cpu=False`` while its own
    docstring (and every sibling detector) said True, so on a GPU run its
    measurements came back as CuPy arrays while the others were NumPy --
    an inconsistency that only surfaced on a CuPy workstation.

    WavesDetector is deliberately the exception: it returns the (large) wave
    functions themselves and is the implicit detector when none is given, so it
    must not force a device-to-host copy of every exit wave.
    """
    from abtem.detectors import WavesDetector

    defaults = [
        (abtem.AnnularDetector(inner=0, outer=20), True),
        (abtem.FlexibleAnnularDetector(), True),
        (
            abtem.SegmentedDetector(
                inner=0, outer=20, nbins_radial=2, nbins_azimuthal=4
            ),
            True,
        ),
        (abtem.PixelatedDetector(), True),
        (WavesDetector(), False),
    ]
    for detector, to_cpu in defaults:
        assert detector.to_cpu is to_cpu, type(detector).__name__


def _finite_crystallite_exit_waves(device="cpu"):
    """A small, non-periodic crystallite disk in a vacuum box, illuminated by
    a plane wave -- the 3DED-style setup PixelatedDetector/WavesDetector's
    margin/window_func are for: real-space exit waves with hard edges at the
    box boundary."""
    from ase.build import bulk

    from abtem.atoms import cut_disk

    bulk_atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    disk = cut_disk(bulk_atoms, box=(16.0, 16.0, 16.0))
    potential = abtem.Potential(disk, gpts=96, slice_thickness=2.0, device=device)
    waves = abtem.PlaneWave(
        energy=200e3, extent=potential.extent, gpts=potential.gpts, device=device
    )
    return waves.build(lazy=False).multislice(
        potential, detectors=abtem.WavesDetector()
    )


@pytest.fixture(scope="module")
def crystallite_exit_waves():
    """The exit waves of `_finite_crystallite_exit_waves(device)`, computed once
    per worker; each call hands out a copy."""
    cache = {}

    def crystallite_exit_waves(device):
        if device not in cache:
            cache[device] = _finite_crystallite_exit_waves(device)
        return cache[device].copy()

    return crystallite_exit_waves


# The detectors that take a margin and a window function.
_MARGIN_WINDOW_DETECTORS = [
    (abtem.PixelatedDetector, dict(max_angle="full")),
    (abtem.WavesDetector, dict()),
]


@devices
def test_margin_window_defaults_reproduce_unmodified_detector(
    device, crystallite_exit_waves
):
    """margin=0.0 and window_func=None (the defaults) must reproduce exactly
    what the detector returned before these parameters existed."""
    exit_waves = crystallite_exit_waves(device)

    for detector_cls, kwargs in _MARGIN_WINDOW_DETECTORS:
        plain = detector_cls(**kwargs).detect(exit_waves)
        explicit_defaults = detector_cls(
            **kwargs, margin=0.0, window_func=None
        ).detect(exit_waves)

        np.testing.assert_array_equal(
            asnumpy(plain.array),
            asnumpy(explicit_defaults.array),
            err_msg=detector_cls.__name__,
        )


@devices
def test_margin_crops_output_shape(device, crystallite_exit_waves):
    """Non-zero margin must shrink the output shape, and _out_base_shape must
    predict the actual shape -- the failure mode a mismatch here would cause
    is a ValueError from a pre-allocated array that doesn't match during
    multislice, not just a wrong-looking result."""
    exit_waves = crystallite_exit_waves(device)

    for detector_cls, kwargs in _MARGIN_WINDOW_DETECTORS:
        plain = detector_cls(**kwargs).detect(exit_waves)
        cropped_detector = detector_cls(**kwargs, margin=1.0)
        cropped = cropped_detector.detect(exit_waves)

        expected_shape = cropped_detector._out_base_shape(exit_waves)[0]
        message = detector_cls.__name__
        assert cropped.base_shape == expected_shape, message
        assert expected_shape[0] < plain.base_shape[0], message
        assert expected_shape[1] < plain.base_shape[1], message


@devices
def test_pixelated_detector_window_reduces_diffuse_background(
    device, crystallite_exit_waves
):
    """Windowing a finite, non-periodic crystallite's exit wave before
    detecting should measurably suppress the diffuse background between
    Bragg spots -- the truncation-rod streaks a hard-edged box produces --
    relative to detecting without a window. Compared before the automatic
    renormalization (which restores overall intensity scale, including in
    this background region) so the comparison isolates the physical
    windowing effect the renormalization is not meant to undo."""
    from abtem.detectors import _window_power_gain

    exit_waves = crystallite_exit_waves(device)

    plain = asnumpy(abtem.PixelatedDetector(max_angle="full").detect(exit_waves).array)
    windowed = asnumpy(
        abtem.PixelatedDetector(max_angle="full", window_func="hann")
        .detect(exit_waves)
        .array
    )
    windowed_raw = windowed / _window_power_gain("hann", exit_waves.base_shape)

    ny, nx = plain.shape[-2:]
    cy, cx = ny // 2, nx // 2
    mask = np.ones((ny, nx), dtype=bool)
    mask[cy - 5 : cy + 5, cx - 5 : cx + 5] = False

    assert windowed_raw[..., mask].mean() < plain[..., mask].mean()


@devices
def test_pixelated_detector_window_matches_manual_renormalization(
    device, crystallite_exit_waves
):
    """Pins down the exact renormalization convention: PixelatedDetector's
    windowed output must equal manually windowing the waves, taking the
    diffraction pattern, and rescaling by 1 / mean(taper**2) -- the window's
    power gain, generalizing the (8/3)**2 constant the 3DED project's own
    analysis tools apply by hand for a Hann window."""
    from abtem.detectors import _window_power_gain

    exit_waves = crystallite_exit_waves(device)

    detected = abtem.PixelatedDetector(
        max_angle="full", window_func="hann", margin=0.5
    ).detect(exit_waves)

    cropped = exit_waves.crop(
        extent=(
            exit_waves.extent[0] - 2 * 0.5,
            exit_waves.extent[1] - 2 * 0.5,
        ),
        centered=True,
    )
    manual = exit_waves.window(window="hann", margin=0.5).diffraction_patterns(
        max_angle="full", parity="same"
    )
    renorm = _window_power_gain("hann", cropped.base_shape)

    np.testing.assert_allclose(
        asnumpy(detected.array), asnumpy(manual.array) * renorm, rtol=1e-6
    )


@devices
def test_windowed_pixelated_detector_alias_matches_pixelated_detector(
    device, crystallite_exit_waves
):
    """WindowedPixelatedDetector exists only so code written against py3DED's
    own WindowedPixelatedDetector (same margin/window_func signature) runs
    unmodified against abTEM directly -- it must produce identical output to
    the equivalent PixelatedDetector call."""
    from abtem.detectors import WindowedPixelatedDetector

    exit_waves = crystallite_exit_waves(device)

    kwargs = dict(max_angle="full", margin=0.5, window_func="hann")
    reference = abtem.PixelatedDetector(**kwargs).detect(exit_waves)
    alias = WindowedPixelatedDetector(**kwargs).detect(exit_waves)

    np.testing.assert_array_equal(asnumpy(reference.array), asnumpy(alias.array))


@pytest.mark.parametrize("fftshift", [True, False])
@pytest.mark.parametrize("gpts", [(64, 65), (65, 64)])
def test_annular_detector_region_is_centred_on_offset(fftshift, gpts):
    # An annulus inner <= |alpha - offset| < outer is symmetric under reflection
    # through `offset`; with `offset` on a grid point and the ring well inside
    # the grid, the reflected grid coincides with itself, so the region's center
    # of mass is exactly `offset`, in whichever storage order it was requested.
    from abtem.measurements import DiffractionPatterns

    base = DiffractionPatterns(
        np.zeros(gpts, dtype=np.float32),
        sampling=(0.02, 0.025),
        fftshift=True,
        metadata={"energy": 100e3},
    )
    ax, ay = base.angular_sampling
    offset = (3 * ax, -2 * ay)
    # Radii off-grid (x.3 pixels) so no pixel sits on a boundary; the ring
    # reaches <= 13.3 px from the centre, inside the >= 32 px half-width.
    detector = abtem.AnnularDetector(inner=2.3 * ax, outer=10.3 * ax, offset=offset)

    region = detector.get_detector_region(base, fftshift=fftshift)

    com = complex(region.center_of_mass(units="mrad").array)
    # float32 angular coordinates: ~1e-7 relative; a one-pixel error is
    # >= 1 / 3.6 of |offset|.
    assert com == pytest.approx(offset[0] + 1.0j * offset[1], rel=1e-5)


@pytest.mark.parametrize(
    "detector",
    [
        abtem.AnnularDetector(inner=30, outer=100, offset=(5.0, -3.0)),
        abtem.FlexibleAnnularDetector(step_size=10, inner=10, outer=80),
        abtem.PixelatedDetector(max_angle=60, resample="uniform"),
        abtem.WavesDetector(),
        abtem.SpectralSlitDetector(width=20, q_max=60, angle=30.0, offset=(5.0, 0.0)),
        abtem.SpectralSlitDetector(corners=(-10.0, 50.0, -5.0, 5.0)),
        abtem.SpectralAnnularDetector(outer=10, q_max=40, angle=45.0),
    ],
    ids=lambda detector: type(detector).__name__,
)
def test_lazy_detect_matches_eager_detect(detector):
    """A lazy block rebuilds the detector from its constructor arguments, which
    must give back the detector itself."""
    rng = np.random.default_rng(0)
    array = rng.normal(size=(3, 32, 32)) + 1j * rng.normal(size=(3, 32, 32))
    waves = abtem.Waves(
        array.astype(np.complex64),
        energy=100e3,
        sampling=0.1,
        ensemble_axes_metadata=[abtem.core.axes.UnknownAxis()],
    )

    eager = detector.detect(waves)
    lazy = detector.detect(waves.ensure_lazy()).compute(progress_bar=False)

    np.testing.assert_array_equal(lazy.array, eager.array)


@pytest.mark.parametrize(
    "detector",
    [
        abtem.AnnularDetector(inner=30, outer=100),
        abtem.FlexibleAnnularDetector(step_size=10, inner=10, outer=80),
        abtem.SegmentedDetector(inner=10, outer=80, nbins_radial=2, nbins_azimuthal=4),
        abtem.PixelatedDetector(max_angle=None),
        abtem.PixelatedDetector(max_angle=60),
        abtem.WavesDetector(),
    ],
    ids=lambda detector: type(detector).__name__
    + str(getattr(detector, "max_angle", "")),
)
@pytest.mark.parametrize(
    "chunks",
    [
        (3, 32, 32),
        (3, 16, 32),
        (3, 32, 11),
        (1, (20, 12), (8, 8, 16)),
    ],
    ids=["unsplit", "split_first_axis", "split_second_axis", "split_both"],
)
@devices
def test_lazy_detect_of_waves_split_along_the_grid_matches_eager(
    device, chunks, detector
):
    """A detector sees the whole grid of lazy waves that are split into several
    dask chunks along the grid."""
    import dask.array as da

    from abtem.core.axes import UnknownAxis
    from abtem.core.backend import asnumpy, copy_to_device

    rng = np.random.default_rng(0)
    array = rng.normal(size=(3, 32, 32)) + 1j * rng.normal(size=(3, 32, 32))
    array = array.astype(np.complex64)
    kwargs = dict(energy=100e3, sampling=0.1, ensemble_axes_metadata=[UnknownAxis()])
    eager = abtem.Waves(copy_to_device(array, device), **kwargs)
    lazy = abtem.Waves(
        copy_to_device(da.from_array(array, chunks=chunks), device), **kwargs
    )

    with abtem.config.set({"fft": "numpy"}):
        expected = detector.detect(eager)
        result = detector.detect(lazy)
        assert result.is_lazy
        computed = result.copy().compute(progress_bar=False)

    expected_array = asnumpy(expected.array)
    np.testing.assert_allclose(
        asnumpy(computed.array),
        expected_array,
        rtol=0,
        atol=1e-5 * np.abs(expected_array).max(),
    )


@pytest.mark.parametrize(
    "detector",
    [
        abtem.AnnularDetector(inner=10, outer=40),
        abtem.FlexibleAnnularDetector(outer=40),
        abtem.SegmentedDetector(
            inner=10, outer=40, nbins_radial=2, nbins_azimuthal=4
        ),
    ],
    ids=["annular", "flexible_annular", "segmented"],
)
def test_radial_detector_show_without_waves_defaults_units(detector):
    """show() from energy, gpts and sampling alone draws in mrad by default."""
    import matplotlib.pyplot as plt

    def drawn(**kwargs):
        detector.show(energy=100e3, gpts=64, sampling=0.05, **kwargs)
        image = np.ma.filled(plt.gcf().axes[0].images[0].get_array(), np.nan)
        plt.close("all")
        return image

    np.testing.assert_array_equal(drawn(), drawn(units="mrad"))


@pytest.mark.parametrize(
    "detector",
    [
        abtem.AnnularDetector(inner=10, outer=40),
        abtem.FlexibleAnnularDetector(outer=40),
        abtem.SegmentedDetector(
            inner=10, outer=40, nbins_radial=2, nbins_azimuthal=4
        ),
    ],
    ids=["annular", "flexible_annular", "segmented"],
)
def test_radial_detector_show_can_be_drawn(detector):
    """show() of a radial detector renders, not only builds the figure: the
    one-region AnnularDetector made a one-colour colormap that matplotlib refused
    when drawing it ("data mapping points must start with x=0 and end with x=1").
    The figure is closed by the autouse `_close_figures` fixture of conftest.py,
    also when drawing it fails."""
    import matplotlib.pyplot as plt

    detector.show(energy=100e3, gpts=64, sampling=0.05)
    plt.gcf().canvas.draw()


@pytest.mark.parametrize("num_colors", [1, 2, 5, 10, 13])
def test_discrete_cmap_gives_the_first_colours_of_its_base_map(num_colors):
    """Region i of a detector plot (values -0.5 to num_colors - 0.5) has colour i
    of the base colormap, for one region as for several."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    from abtem.visualize.visualizations import discrete_cmap

    base = "tab10" if num_colors <= 10 else "tab20"
    cmap = discrete_cmap(num_colors=num_colors, base_cmap=base)
    norm = Normalize(vmin=-0.5, vmax=num_colors - 0.5)
    np.testing.assert_allclose(
        cmap(norm(np.arange(num_colors))),
        plt.get_cmap(base)(range(num_colors)),
    )


@pytest.fixture
def float64_numpy_fft():
    with abtem.config.set({"precision": "float64", "fft": "numpy"}):
        yield


@pytest.fixture
def on_device(device):
    with abtem.config.set({"device": device}):
        yield


def _real_space_setup(sampling, energy=60e3, scan_gpts=(3, 4), cells=(2, 1, 1)):
    import ase.build

    atoms = ase.build.mx2("WSe2", vacuum=2) * cells
    potential = abtem.Potential(atoms, sampling=sampling, slice_thickness=2)
    probe = abtem.Probe(energy=energy, semiangle_cutoff=20)
    probe.grid.match(potential)
    scan = abtem.GridScan(
        start=(0, 0), end=(0.5, 1), fractional=True, potential=potential, gpts=scan_gpts
    )
    return potential, probe, scan


@pytest.fixture(scope="module")
def exit_waves():
    """The eager exit waves of `_real_space_setup(sampling)` through an entry point
    ("scan", "multislice" or "prism") with a WavesDetector, computed once per
    worker; each call hands out a copy."""
    cache = {}

    def exit_waves(entry, sampling, device):
        key = (entry, sampling, device)
        if key not in cache:
            with abtem.config.set(
                {"precision": "float64", "fft": "numpy", "device": device}
            ):
                potential, probe, scan = _real_space_setup(sampling)
                cache[key] = _run_waves_detector(
                    entry, potential, probe, scan, abtem.WavesDetector(), False
                )
        return cache[key].copy()

    return exit_waves


# The lazy detect takes the block path of the lazy scan, and the eager scan
# detects eager waves as the eager detect does.
@pytest.mark.float64
@pytest.mark.usefixtures("float64_numpy_fft", "on_device")
@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("entry_point", ["detect", "scan_lazy"])
def test_real_space_pixelated_detector_declares_what_it_returns(
    entry_point, device, exit_waves
):
    """PixelatedDetector(reciprocal_space=False) declares the shape and sampling
    of the intensity image it returns, |psi|^2 on the waves' grid or on the grid
    `resample` gives, through every entry point."""
    potential, probe, scan = _real_space_setup(sampling=0.05)
    waves = exit_waves("scan", 0.05, device)

    for resample in (False, 0.1):
        detector = abtem.PixelatedDetector(reciprocal_space=False, resample=resample)

        expected = np.abs(to_host_array(waves)) ** 2
        expected_sampling = waves.sampling
        if resample:
            gpts = tuple(int(np.ceil(e / resample)) for e in waves.extent)
            expected_sampling = tuple(e / n for e, n in zip(waves.extent, gpts))
            expected = to_host_array(waves.intensity().interpolate(sampling=resample))
            assert expected.shape[-2:] == gpts

        if entry_point == "detect":
            result = detector.detect(waves)
        else:
            result = probe.scan(potential, scan=scan, detectors=detector, lazy=True)

        message = f"resample={resample}"
        assert result.shape == expected.shape, message
        result = result.compute(scheduler="synchronous") if result.is_lazy else result
        assert result.shape == expected.shape, message
        np.testing.assert_allclose(
            (result.axes_metadata[-2].sampling, result.axes_metadata[-1].sampling),
            expected_sampling,
            rtol=1e-12,
            err_msg=message,
        )
        np.testing.assert_allclose(
            to_host_array(result),
            expected,
            rtol=0,
            atol=1e-12 * expected.max(),
            err_msg=message,
        )


@pytest.mark.usefixtures("float64_numpy_fft")
@pytest.mark.parametrize("lazy", [False, True])
def test_real_space_pixelated_detector_multislice(lazy):
    potential, probe, _ = _real_space_setup(sampling=0.05)
    waves = probe.multislice(potential, detectors=abtem.WavesDetector(), lazy=False)
    expected = np.abs(waves.array) ** 2

    result = probe.multislice(
        potential,
        detectors=abtem.PixelatedDetector(reciprocal_space=False),
        lazy=lazy,
    )
    result = result.compute(scheduler="synchronous") if lazy else result

    assert result.shape == expected.shape == (128, 240)
    np.testing.assert_allclose(
        result.array, expected, rtol=0, atol=1e-12 * expected.max()
    )


@pytest.mark.usefixtures("float64_numpy_fft")
@pytest.mark.parametrize("lazy", [False, True])
def test_real_space_pixelated_detector_multi_energy(lazy):
    energies = [50e3, 60e3, 70e3, 80e3]
    potential, probe, scan = _real_space_setup(
        sampling=0.1, energy=energies, scan_gpts=(2, 3), cells=(1, 1, 1)
    )
    detector = abtem.PixelatedDetector(reciprocal_space=False)

    result = probe.scan(potential, scan=scan, detectors=detector, lazy=lazy)
    result = result.compute(scheduler="synchronous") if lazy else result

    energy_axis = [type(a).__name__ for a in result.axes_metadata].index("EnergyAxis")
    assert result.shape[energy_axis] == len(energies)
    for i, energy in enumerate(energies):
        single = abtem.Probe(energy=energy, semiangle_cutoff=20).scan(
            potential, scan=scan, detectors=abtem.WavesDetector(), lazy=False
        )
        expected = np.abs(single.array) ** 2
        np.testing.assert_allclose(
            np.take(result.array, i, axis=energy_axis),
            expected,
            rtol=0,
            atol=1e-12 * expected.max(),
        )


def _segmented(outer):
    return abtem.SegmentedDetector(
        nbins_radial=3, nbins_azimuthal=4, inner=20, outer=outer, rotation=0.3
    )


# The lazy detect takes the block path of the lazy scan; the eager scan and the
# lazy multislice add no path of their own.
@pytest.mark.usefixtures("float64_numpy_fft")
@pytest.mark.parametrize("entry_point", ["detect", "scan_lazy", "multislice"])
def test_segmented_detector_without_outer_matches_an_explicit_cutoff(entry_point):
    """Without an outer angle the detector integrates up to the antialias cutoff
    angle of the detected waves."""
    potential, probe, scan = _real_space_setup(
        sampling=0.1, scan_gpts=(3, 5), cells=(1, 1, 1)
    )
    lazy = entry_point.endswith("_lazy")

    def detected(outer):
        detector = _segmented(outer)
        if entry_point.startswith("detect"):
            waves = probe.scan(
                potential, scan=scan, detectors=abtem.WavesDetector(), lazy=False
            )
            result = detector.detect(waves.ensure_lazy() if lazy else waves)
        elif entry_point.startswith("scan"):
            result = probe.scan(potential, scan=scan, detectors=detector, lazy=lazy)
        else:
            result = probe.multislice(potential, detectors=detector, lazy=lazy)
        return result.compute(scheduler="synchronous") if result.is_lazy else result

    waves = probe.multislice(
        potential, detectors=abtem.WavesDetector(), lazy=False
    )
    outer = min(waves.cutoff_angles)

    result = detected(None)
    expected = detected(outer)

    np.testing.assert_array_equal(result.array, expected.array)
    assert result.axes_metadata[-2].sampling == pytest.approx((outer - 20) / 3)


@pytest.mark.usefixtures("float64_numpy_fft")
@pytest.mark.parametrize("lazy", [False, True])
def test_segmented_detector_without_outer_refuses_multi_energy(lazy):
    potential, _, scan = _real_space_setup(
        sampling=0.1, scan_gpts=(3, 5), cells=(1, 1, 1)
    )
    probe = abtem.Probe(energy=[50e3, 60e3, 70e3], semiangle_cutoff=20)
    probe.grid.match(potential)

    with pytest.raises(RuntimeError, match="cannot auto-size"):
        probe.scan(potential, scan=scan, detectors=_segmented(None), lazy=lazy)


def test_real_space_pixelated_detector_refuses_uniform_resampling():
    # "uniform" equalises the angular sampling of diffraction patterns
    with pytest.raises(ValueError, match="diffraction patterns only"):
        abtem.PixelatedDetector(reciprocal_space=False, resample="uniform")


@pytest.mark.parametrize("max_angle", [0, 0.0, -1, -0.5, np.int64(0), np.float32(-3)])
def test_pixelated_detector_refuses_a_non_positive_max_angle(max_angle):
    # a non-positive angle selects no pattern: it is refused at construction
    with pytest.raises(ValueError, match="max_angle must be positive"):
        abtem.PixelatedDetector(max_angle=max_angle)


@pytest.mark.parametrize("max_angle", [None, "valid", "cutoff", "full", 30, 0.5])
def test_pixelated_detector_accepts_a_positive_max_angle_or_a_name(max_angle):
    assert abtem.PixelatedDetector(max_angle=max_angle).max_angle == max_angle


def _run_waves_detector(entry, potential, probe, scan, detector, lazy):
    if entry == "scan":
        return probe.scan(potential, scan=scan, detectors=detector, lazy=lazy)
    if entry == "multislice":
        return probe.multislice(potential, detectors=detector, lazy=lazy)
    if entry == "prism":
        s_matrix = abtem.SMatrix(potential=potential, energy=60e3, semiangle_cutoff=20)
        return s_matrix.scan(scan=scan, detectors=detector, lazy=lazy)
    raise ValueError(entry)


# (32, 48) crops, (80, 128) pads the (64, 111) exit-wave grid; both differ along
# x and y and from the (3, 4) scan, so a swapped or misplaced axis changes the shape
@pytest.mark.float64
@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("entry", ["detect", "scan", "multislice", "prism"])
def test_waves_detector_gpts_matches_downsample(entry, lazy, device, exit_waves):
    """`WavesDetector(gpts)` gives what `Waves.downsample(gpts)` gives on the
    full-grid waves: `gpts` points over the unchanged extent."""
    # "detect" detects the exit waves of the scan
    full = exit_waves("scan" if entry == "detect" else entry, 0.1, device)
    for gpts in [(32, 48), (80, 128)]:
        with abtem.config.set(
            {"precision": "float64", "fft": "numpy", "device": device}
        ):
            expected = full.downsample(gpts=gpts)
            detector = abtem.WavesDetector(gpts=gpts)
            if entry == "detect":
                result = detector.detect(full.copy().ensure_lazy() if lazy else full)
            else:
                potential, probe, scan = _real_space_setup(sampling=0.1)
                result = _run_waves_detector(
                    entry, potential, probe, scan, detector, lazy
                )
            declared_shape = result.shape
            result = result.compute() if lazy else result

        message = f"gpts={gpts}"
        assert declared_shape == result.shape == expected.shape, message
        assert np.allclose(result.sampling, expected.sampling, rtol=1e-12, atol=0)
        assert np.allclose(result.extent, full.extent, rtol=1e-12, atol=0)
        assert result.antialias_cutoff_gpts == expected.antialias_cutoff_gpts
        expected_array = to_host_array(expected)
        scale = np.abs(expected_array).max()
        np.testing.assert_allclose(
            to_host_array(result),
            expected_array,
            rtol=0,
            atol=1e-12 * scale,
            err_msg=message,
        )


@pytest.mark.float64
@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("lazy", [False, True])
def test_waves_detector_without_gpts_returns_scanned_waves(lazy, device, exit_waves):
    """No `gpts`, as `None` or an empty tuple, leaves ensemble waves as they are."""
    waves = exit_waves("scan", 0.1, device)
    for gpts in (None, ()):
        with abtem.config.set(
            {"precision": "float64", "fft": "numpy", "device": device}
        ):
            source = waves.copy().ensure_lazy() if lazy else waves
            result = abtem.WavesDetector(gpts=gpts).detect(source)
            result = result.compute() if lazy else result

        assert result.shape == waves.shape, gpts
        assert np.array_equal(result.sampling, waves.sampling), gpts
        assert np.array_equal(to_host_array(result), to_host_array(waves)), gpts


@pytest.mark.float64  # sets double precision in its body; Metal cannot hold it
@pytest.mark.parametrize("device", ["cpu", gpu])
def test_waves_detector_without_gpts_declares_the_dtype_of_the_waves(device):
    """Without resampling the detected waves are the waves themselves, so a
    lazy detection must declare their dtype, not the configured precision.
    `gpts=()` declared complex128 for complex64 waves under float64 precision
    (it tested `gpts is not None`) and then computed complex64."""
    rng = np.random.default_rng(0)
    array = (rng.standard_normal((2, 8, 8)) + 1j * rng.standard_normal((2, 8, 8)))
    waves = abtem.Waves(
        array.astype(np.complex64),
        energy=100e3,
        extent=(4.0, 4.0),
        ensemble_axes_metadata=[abtem.core.axes.OrdinalAxis(values=(0, 1))],
    )
    waves = waves.copy_to_device(device)

    for gpts in (None, ()):
        with abtem.config.set({"precision": "float64"}):
            result = abtem.WavesDetector(gpts=gpts).detect(waves.copy().ensure_lazy())
            declared = result.array.dtype
            computed = result.compute().array.dtype
        assert declared == computed == np.complex64, (gpts, declared, computed)


@devices
@pytest.mark.parametrize("pair", [tuple, list])
def test_pixelated_detector_downsamples_to_two_samplings(device, pair):
    # both samplings are coarser than the waves' (0.1 and 0.077 1 / Å)
    probe = abtem.Probe(
        energy=100e3,
        semiangle_cutoff=20,
        extent=(10, 13),
        gpts=(64, 80),
        device=device,
    )
    waves = probe.build()
    detector = abtem.PixelatedDetector(resample=pair((0.137, 0.15)))

    detected = detector.detect(waves)

    assert detected.sampling == (0.137, 0.15)
    # the pre-allocated output shape is the computed one
    assert detected.base_shape == detector._out_base_shape(waves)[0] == (22, 20)


def _resample_entries(device):
    # the waves are sampled at (0.1, 0.0769) 1 / Å, unequal along the two axes;
    # a PRISM reduction at interpolation 2 at (0.2, 0.154) 1 / Å
    atoms = ase.Atoms("C", positions=[(5, 6.5, 1)], cell=(10, 13, 2))
    potential = abtem.Potential(atoms, gpts=(64, 80), device=device)
    phonon_potential = abtem.Potential(
        abtem.FrozenPhonons(atoms, num_configs=3, sigmas=0.1, seed=1),
        gpts=(64, 80),
        device=device,
    )
    # the step is a whole number of pixels of the PRISM grids, (11, 7) of (44, 56)
    scan = abtem.GridScan(start=(0, 0), end=(5, 6.5), gpts=(2, 4))

    def probe(energy=100e3):
        return abtem.Probe(
            energy=energy,
            semiangle_cutoff=20,
            extent=(10, 13),
            gpts=(64, 80),
            device=device,
        )

    def s_matrix(**kwargs):
        return abtem.SMatrix(
            potential=potential,
            energy=100e3,
            semiangle_cutoff=20,
            device=device,
            **kwargs,
        )

    return {
        "scan": lambda d: probe().scan(potential, scan=scan, detectors=d, lazy=False),
        "lazy scan": lambda d: probe().scan(
            potential, scan=scan, detectors=d, lazy=True
        ),
        "detect": lambda d: d.detect(
            probe().multislice(potential, scan=scan, lazy=False)
        ),
        "lazy detect": lambda d: d.detect(
            probe().multislice(potential, scan=scan, lazy=True)
        ),
        "lazy frozen-phonon scan": lambda d: probe().scan(
            phonon_potential, scan=scan, detectors=d, lazy=True
        ),
        "multi-energy lazy scan": lambda d: probe([50e3, 60e3, 70e3]).scan(
            potential, scan=scan, detectors=d, lazy=True
        ),
        "prism scan": lambda d: s_matrix(interpolation=2).scan(
            scan=scan, detectors=d, lazy=True
        ),
        # a cropped window: detected on the padded full grid
        "cropped-window prism scan": lambda d: s_matrix(
            interpolation=2, upsample=True, window_gpts=48
        ).scan(scan=scan, detectors=d, lazy=True),
    }


_RESAMPLE_ENTRIES = (
    "scan",
    "lazy scan",
    "detect",
    "lazy detect",
    "lazy frozen-phonon scan",
    "multi-energy lazy scan",
    "prism scan",
    "cropped-window prism scan",
)


@devices
@pytest.mark.parametrize("entry", _RESAMPLE_ENTRIES)
# a number is the only cut that matches the pixel counts of a multi-energy ensemble;
# None keeps the whole grid
@pytest.mark.parametrize("max_angle", ["valid", 60.0, None])
# finer along both axes, along x only, along y only, uniform, coarser
@pytest.mark.parametrize(
    "resample", [0.05, (0.09, 0.2), (0.2, 0.07), "uniform", (0.12, 0.08)]
)
def test_pixelated_detector_resample_equals_interpolate(
    device, entry, max_angle, resample
):
    """A resampling detector gives the patterns of the same run without
    resampling, interpolated with DiffractionPatterns.interpolate, for samplings
    coarser and finer than the waves'."""
    run = _resample_entries(device)[entry]
    expected = run(abtem.PixelatedDetector(max_angle=max_angle))
    expected = expected.compute().interpolate(sampling=resample)

    result = run(abtem.PixelatedDetector(max_angle=max_angle, resample=resample))
    declared = result.shape
    result = result.compute()

    assert declared == result.shape == expected.shape
    assert result.sampling == expected.sampling
    expected = to_host_array(expected.array)
    np.testing.assert_allclose(
        to_host_array(result.array), expected, rtol=0, atol=1e-5 * expected.max()
    )


@lazy_params
def test_margin_window_with_an_energy_ensemble(lazy):
    """A multi-energy ensemble is cropped to one pixel count for every energy
    (PixelatedDetector._match_ensemble). With a margin, that count must come
    from the margin-cropped waves -- the crop changes the reciprocal sampling --
    so each member still equals the single-energy detection."""
    from ase.build import bulk

    # small and coarse (136 x 136 gpts): still 50 pixels within max_angle at
    # 300 keV, and an ensemble crop taken before the margin gives 70
    atoms = bulk("Si", cubic=True).repeat((2, 2, 1))
    potential = abtem.Potential(atoms, sampling=0.08, slice_thickness=2.0)
    energies = [100e3, 300e3]
    detector = abtem.PixelatedDetector(max_angle=60, margin=1.5, window_func="hann")

    ensemble = abtem.PlaneWave(energy=energies).multislice(
        potential, detectors=detector, lazy=lazy
    )
    ensemble = asnumpy(ensemble.compute().array if lazy else ensemble.array)

    for member, energy in zip(ensemble, energies):
        single = asnumpy(
            abtem.PlaneWave(energy=energy)
            .multislice(potential, detectors=detector, lazy=False)
            .array
        )
        if energy == max(energies):
            # it sets the ensemble crop: the pixels within max_angle of the
            # margin-cropped waves, not of the uncropped ones (which would
            # reach beyond max_angle at the coarser sampling)
            assert member.shape == single.shape
        # members share the highest energy's crop; compare the common centre
        nx, ny = single.shape
        ox, oy = (member.shape[0] - nx) // 2, (member.shape[1] - ny) // 2
        np.testing.assert_allclose(member[ox : ox + nx, oy : oy + ny], single, atol=1e-7)


def _unit_modulus_waves(device="cpu", dtype=np.complex128, gpts=(48, 40)):
    """Waves of unit modulus and random phase on a 0.1 A grid, and their array. A
    margin of 0.5 A is 5 pixels per side, so the detected grid is (38, 30)."""
    rng = np.random.default_rng(0)
    array = np.exp(2j * np.pi * rng.random(gpts)).astype(dtype)
    waves = abtem.Waves(array, energy=100e3, sampling=0.1).copy_to_device(device)
    return waves, array


def _hann(n):
    """The periodic Hann window, by hand."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def test_window_power_gain_of_a_square_hann_window_is_eight_thirds_squared():
    """The (8/3)**2 that the 3DED project's analysis tools apply by hand."""
    from abtem.detectors import _window_power_gain

    for shape in [(32, 32), (48, 40), (33, 65)]:
        assert _window_power_gain("hann", shape) == pytest.approx((8 / 3) ** 2)


@float64_devices
def test_window_detection_matches_a_hand_computed_reference(device):
    """The margin crop, the taper and the power gain are made by hand, in float64,
    from the array of the waves; only the plain detectors are used, for the
    normalization of the Fourier transform and the intensity."""
    waves, array = _unit_modulus_waves(device)
    cropped = array[5:-5, 5:-5]
    taper = np.outer(_hann(38), _hann(30))
    gain = 1 / np.mean(taper**2)
    windowed = abtem.Waves(cropped * taper, energy=100e3, sampling=0.1)

    kwargs = dict(margin=0.5, window_func="hann")

    detected = abtem.PixelatedDetector(max_angle="full", **kwargs).detect(waves)
    reference = abtem.PixelatedDetector(max_angle="full").detect(windowed)
    np.testing.assert_allclose(
        to_host_array(detected),
        to_host_array(reference) * gain,
        rtol=1e-10,
        atol=1e-10 * to_host_array(reference).max() * gain,
    )

    images = abtem.PixelatedDetector(reciprocal_space=False, **kwargs).detect(waves)
    np.testing.assert_allclose(
        to_host_array(images), np.abs(cropped * taper) ** 2 * gain, rtol=1e-10
    )

    detected_waves = abtem.WavesDetector(**kwargs).detect(waves)
    np.testing.assert_allclose(
        to_host_array(detected_waves), cropped * taper * np.sqrt(gain), rtol=1e-10
    )


@float64_devices
@pytest.mark.parametrize("window", ["hann", ("tukey", 0.3), "blackman"])
def test_window_detection_preserves_the_total_intensity(device, window):
    """For waves of constant modulus the sum of the squared taper is the number of
    pixels over the power gain, so the renormalization restores the total
    intensity of the unwindowed detection (Parseval), whatever the window."""
    waves, _ = _unit_modulus_waves(device)

    total = to_host_array(abtem.PixelatedDetector(max_angle=None).detect(waves)).sum()
    windowed = abtem.PixelatedDetector(max_angle=None, window_func=window)
    np.testing.assert_allclose(
        to_host_array(windowed.detect(waves)).sum(), total, rtol=1e-10
    )


@pytest.mark.parametrize("precision", ["float32", "float64"])
@devices
@lazy_params
def test_margin_window_keep_the_precision_of_the_waves(device, lazy, precision):
    """The taper and the power gain are float64 numbers; neither may widen the
    complex64 waves, whatever the configured precision, and a lazy detection must
    declare the dtype that it computes. Only the resampling to `gpts` works in the
    configured precision, as without a margin."""
    if precision == "float64":
        skip_float64_on_single_precision_arrays(device, "widened to complex128")
    waves, _ = _unit_modulus_waves(device, dtype=np.complex64)
    kwargs = dict(margin=0.5, window_func="hann")
    resampled = np.complex64 if precision == "float32" else np.complex128
    detectors = [
        (abtem.PixelatedDetector(max_angle="full", **kwargs), np.float32),
        (abtem.PixelatedDetector(reciprocal_space=False, **kwargs), np.float32),
        (abtem.WavesDetector(**kwargs), np.complex64),
        (abtem.WavesDetector(gpts=(16, 16), **kwargs), resampled),
    ]
    with abtem.config.set({"precision": precision}):
        for detector, dtype in detectors:
            result = detector.detect(waves.copy().ensure_lazy() if lazy else waves)
            declared = result.array.dtype
            computed = result.compute().array.dtype if lazy else declared
            assert declared == computed == dtype, (detector, declared, computed)


@devices
@lazy_params
def test_waves_detector_margin_with_gpts_matches_the_eager_waves(device, lazy):
    """`gpts` points over the extent of the margin-cropped waves: the lazy graph is
    built from `_out_base_shape` and the axes metadata, which must agree with what
    the blocks compute."""
    waves, _ = _unit_modulus_waves(device, dtype=np.complex64)
    detector = abtem.WavesDetector(gpts=(16, 16), margin=0.5, window_func="hann")

    eager = detector.detect(waves)
    result = detector.detect(waves.copy().ensure_lazy() if lazy else waves)
    declared_shape = result.shape
    result = result.compute() if lazy else result

    assert declared_shape == result.shape == (16, 16)
    # the margin-cropped extent is (3.8, 3.0) A
    np.testing.assert_allclose(result.sampling, (3.8 / 16, 3.0 / 16))
    np.testing.assert_allclose(result.extent, (3.8, 3.0))
    np.testing.assert_allclose(
        to_host_array(result), to_host_array(eager), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("max_angle", ["full", 40.0])
@lazy_params
def test_components_with_margin_and_window_match_the_intensity_detection(
    lazy, max_angle
):
    """The total component of a frozen-phonon ensemble is the mean of the
    intensities of the configurations, so with a margin and a window it must equal
    the plain detection with the same margin and window: the amplitudes carry the
    square root of the power gain, the intensity its first power."""
    atoms = ase.build.bulk("Si", cubic=True)
    frozen_phonons = abtem.FrozenPhonons(atoms, num_configs=3, sigmas=0.1, seed=3)
    potential = abtem.Potential(frozen_phonons, sampling=0.1, slice_thickness=2.0)
    kwargs = dict(max_angle=max_angle, margin=1.0, window_func="hann")

    def detect(**detector_kwargs):
        measurement = abtem.PlaneWave(energy=100e3).multislice(
            potential,
            detectors=abtem.PixelatedDetector(**kwargs, **detector_kwargs),
            lazy=lazy,
        )
        return to_host_array(measurement.compute() if lazy else measurement)

    plain = detect()
    total = detect(components="total")
    assert total.shape == plain.shape
    np.testing.assert_allclose(total, plain, rtol=1e-4, atol=1e-6 * plain.max())

    elastic = detect(components="elastic")
    diffuse = detect(components="diffuse")
    np.testing.assert_allclose(
        elastic + diffuse, plain, rtol=1e-3, atol=1e-5 * plain.max()
    )


def test_window_power_gain_is_computed_once_per_window_and_grid():
    from scipy.signal import windows

    from abtem.detectors import _window_power_gain

    _window_power_gain.cache_clear()
    shape = (40, 24)
    gain = _window_power_gain("hann", shape)
    taper = np.outer(windows.get_window("hann", 40), windows.get_window("hann", 24))
    assert gain == float(1.0 / np.mean(taper**2))

    assert _window_power_gain("hann", shape) == gain
    assert _window_power_gain.cache_info().hits == 1
    assert _window_power_gain("hann", (40, 25)) != gain
    assert _window_power_gain("hamming", shape) != gain


def _scanned_waves(device, lazy, shape=(5, 4)):
    """Waves on a scan of 5 by 4 positions (unequal, so a swapped axis fails), whose
    lazy chunks of 2 and 3 positions are crossed by a reversed axis."""
    axes = [
        ScanAxis(label="x", sampling=0.5, offset=0.25),
        ScanAxis(label="y", sampling=0.4, offset=-0.2),
    ][: len(shape)]
    rng = np.random.default_rng(0)
    array = rng.random(shape + (32, 32)) + 1j * rng.random(shape + (32, 32))
    waves = abtem.Waves(
        copy_to_device(array.astype(np.complex64), device),
        energy=100e3,
        sampling=0.1,
        ensemble_axes_metadata=axes,
    )
    if lazy:
        waves = waves.ensure_lazy(chunks=(2, 3, -1, -1)[: len(shape)] + (-1, -1))
    return waves


_FULL = slice(None)
_REVERSED = slice(None, None, -1)

# (index of a reversed scan, index of the same positions in increasing order)
_REVERSED_SCANS = [
    ((_REVERSED,), (_FULL,)),
    ((_FULL, _REVERSED), (_FULL, _FULL)),
    ((_REVERSED, _REVERSED), (_FULL, _FULL)),
    ((np.arange(5)[::-1],), (_FULL,)),
    ((slice(None, None, -2), _FULL), (slice(0, None, 2), _FULL)),
    ((_FULL, [3, 1]), (_FULL, slice(1, None, 2))),
]

# Detectors whose output has the scan as its base axes, and those that keep it as
# ensemble axes, with a reduction of the output to images
_REDUCING_DETECTORS = [
    abtem.AnnularDetector(inner=0, outer=40),
    abtem.SpectralSlitDetector(width=20, q_max=60, angle=30.0),
    abtem.SpectralAnnularDetector(outer=10, q_max=40, angle=45.0),
]
_KEEPING_DETECTORS = [
    (
        abtem.FlexibleAnnularDetector(step_size=10, inner=10, outer=80),
        lambda m: m.integrate_radial(10, 60),
    ),
    (
        abtem.SegmentedDetector(inner=10, outer=80, nbins_radial=2, nbins_azimuthal=4),
        lambda m: m.integrate(radial_limits=(10, 80)),
    ),
    (abtem.PixelatedDetector(max_angle=60), lambda m: m.integrate_radial(10, 60)),
    (abtem.WavesDetector(), lambda m: abtem.AnnularDetector(0, 40).detect(m)),
]


def _host(measurement):
    return asnumpy(measurement.copy().compute().array)


@lazy_params
@devices
@pytest.mark.parametrize(
    "detector", _REDUCING_DETECTORS, ids=lambda d: type(d).__name__
)
@pytest.mark.parametrize("item, increasing", _REVERSED_SCANS)
def test_a_detector_reduces_reversed_scanned_waves_to_the_images_in_order(
    detector, item, increasing, lazy, device
):
    waves = _scanned_waves(device, lazy)

    reversed_images = detector.detect(waves[item])
    images = detector.detect(waves[increasing])

    assert type(reversed_images) is Images
    assert reversed_images.sampling == pytest.approx(images.sampling)
    expected = _host(images)
    np.testing.assert_allclose(
        _host(reversed_images), expected, rtol=0, atol=1e-6 * np.ptp(expected)
    )


@lazy_params
@devices
def test_a_detector_reduces_a_reversed_line_scan_to_the_line_profile_in_order(
    lazy, device
):
    waves = _scanned_waves(device, lazy, shape=(5,))
    detector = abtem.AnnularDetector(inner=0, outer=40)

    profiles = detector.detect(waves[::-1])

    assert type(profiles) is RealSpaceLineProfiles
    assert profiles.sampling == pytest.approx(0.5)
    expected = _host(detector.detect(waves))
    np.testing.assert_allclose(
        _host(profiles), expected, rtol=0, atol=1e-6 * np.ptp(expected)
    )


@lazy_params
@devices
@pytest.mark.parametrize(
    "detector, reduction", _KEEPING_DETECTORS, ids=lambda d: type(d).__name__
)
@pytest.mark.parametrize("item, increasing", _REVERSED_SCANS)
def test_a_detector_keeps_the_order_of_reversed_scanned_waves_a_reduction_restores_it(
    detector, reduction, item, increasing, lazy, device
):
    waves = _scanned_waves(device, lazy)

    kept = detector.detect(waves[item])
    expected = detector.detect(waves)[item]

    assert type(kept) is type(expected)
    assert kept.ensemble_axes_metadata == expected.ensemble_axes_metadata
    np.testing.assert_allclose(
        _host(kept), _host(expected), rtol=0, atol=1e-6 * np.ptp(_host(expected))
    )
    images = reduction(detector.detect(waves[increasing]))
    reversed_images = reduction(kept)
    assert type(reversed_images) is Images
    assert reversed_images.sampling == pytest.approx(images.sampling)
    np.testing.assert_allclose(
        _host(reversed_images),
        _host(images),
        rtol=0,
        atol=1e-6 * np.ptp(np.abs(_host(images))),
    )


@lazy_params
@devices
@pytest.mark.parametrize(
    "detector",
    _REDUCING_DETECTORS + [d for d, _ in _KEEPING_DETECTORS],
    ids=lambda d: type(d).__name__,
)
@pytest.mark.parametrize("item", [_FULL, slice(1, 4), slice(None, None, 2)])
def test_a_detector_applies_to_waves_in_increasing_order_as_to_any_array_object(
    detector, item, lazy, device
):
    waves = _scanned_waves(device, lazy)[item]

    result = detector.detect(waves)
    expected = ArrayObject.apply_transform(waves, detector)

    if device == "cpu":
        np.testing.assert_array_equal(_host(result), _host(expected))
    else:
        # The two routes sum on the GPU in a different order, which float32
        # does not reproduce bit for bit (Metal differs by ~3e-7 relative).
        np.testing.assert_allclose(_host(result), _host(expected), rtol=1e-5)
    assert result.axes_metadata == expected.axes_metadata


@lazy_params
@devices
@pytest.mark.parametrize(
    "detector",
    _REDUCING_DETECTORS + [d for d, _ in _KEEPING_DETECTORS],
    ids=lambda d: type(d).__name__,
)
@pytest.mark.parametrize("item", [(slice(2, 2),), (_FULL, slice(1, 1))])
def test_a_detector_of_scanned_waves_sliced_to_no_positions_gives_an_empty_result(
    detector, item, lazy, device
):
    """A scan axis of length 0 has one empty chunk; the result has the shape and
    axes of the eager detection of the same selection (0 by 4 and 5 by 0
    positions)."""
    result = detector.detect(_scanned_waves(device, lazy)[item])
    expected = detector.detect(_scanned_waves(device, lazy=False)[item])

    assert 0 in expected.shape
    assert result.shape == expected.shape
    assert result.axes_metadata == expected.axes_metadata


@pytest.mark.parametrize(
    "transform",
    [abtem.AnnularDetector(inner=0, outer=40), abtem.CTF(defocus=50)],
    ids=lambda transform: type(transform).__name__,
)
def test_apply_transform_of_reversed_waves_passes_max_batch_on(transform, monkeypatch):
    """A transform of reversed waves, whose output keeps the scan or reduces it,
    reaches ArrayObject with the batch size given. The test is of the waves' own
    method, so it pins no device."""
    calls = []
    apply_transform = ArrayObject.apply_transform

    def spy(self, transform, max_batch="auto"):
        calls.append(max_batch)
        return apply_transform(self, transform, max_batch)

    monkeypatch.setattr(ArrayObject, "apply_transform", spy)

    _scanned_waves("cpu", lazy=False)[::-1].apply_transform(transform, max_batch=3)

    assert calls[-1] == 3


def test_new_detector_parameters_follow_the_positional_ones_of_the_last_release():
    # `sensitivity` was inserted before `to_cpu`, so a positional `to_cpu` named a
    # parameter the caller never passed (or went to `sensitivity` silently).
    annular = abtem.AnnularDetector(50, 150, (0.0, 0.0), False, "file")
    assert (annular.to_cpu, annular.url, annular.sensitivity) == (False, "file", None)

    flexible = abtem.FlexibleAnnularDetector(2.0, 50, 150, False, "file")
    assert (flexible.to_cpu, flexible.url, flexible.sensitivity) == (
        False,
        "file",
        None,
    )

    segmented = abtem.SegmentedDetector(2, 3, 50, 150, 0.0, (0.0, 0.0), False, "file")
    assert (segmented.to_cpu, segmented.url, segmented.sensitivity) == (
        False,
        "file",
        None,
    )


@pytest.mark.parametrize("gpts", [64, 65])
@pytest.mark.parametrize("nbins_azimuthal, rotation", [(4, np.pi / 4), (8, 0.0)])
def test_opposite_segments_have_as_many_pixels(gpts, nbins_azimuthal, rotation):
    """Pixels on an edge between two segments fell on either side of it by rounding,
    which gave a constant signal in the difference of opposite segments."""
    for extent in (9.3, 11.7, 23.4):
        bins = abtem.measurements._polar_detector_bins_uncached(
            (gpts, gpts), (1 / extent,) * 2, 0.1, 1.3, 1, nbins_azimuthal, rotation
        )
        counts = np.bincount(bins[bins >= 0], minlength=nbins_azimuthal)
        half = nbins_azimuthal // 2
        np.testing.assert_array_equal(counts[:half], counts[half:])


def test_differentials_have_the_sign_of_the_center_of_mass():
    """The first region of a direction is the positive one; it was subtracted."""
    probe = abtem.Probe(energy=200e3, semiangle_cutoff=15, extent=12, gpts=96)
    waves = probe.build(abtem.GridScan((0, 0), (1, 1), gpts=(2, 3)), lazy=False)
    patterns = waves.diffraction_patterns(max_angle=40)
    for axis in (-2, -1):
        moved = patterns.__class__(
            np.roll(patterns.array, 3, axis=axis), **patterns._copy_kwargs(("array",))
        )
        segments = moved.polar_binning(1, 4, 0, 30, rotation=np.pi / 4)
        # segments between 45, 135, 225, 315 and 405 degrees: +y, -x, -y, +x
        differentials = segments.differentials((3, 1), (0, 2), return_complex=True)
        for signal in (differentials.array, moved.center_of_mass().array):
            along, across = signal.real, signal.imag
            if axis == -1:
                along, across = across, along
            assert np.all(along > 5 * np.abs(across))
