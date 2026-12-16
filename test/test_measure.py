import copy
import functools
import math
import operator
import pickle
import re
import sys
import types
import warnings
from fractions import Fraction

import ase
import dask.array as da
import hypothesis.strategies as st
import numpy as np
import pytest
import scipy.interpolate
import scipy.ndimage
import scipy.signal
import strategies as abtem_st
from dask.core import get_deps
from hypothesis import HealthCheck, assume, given, settings
from hypothesis.strategies import composite
from utils import (
    _gpu_count,
    assert_array_matches_device,
    devices,
    ensure_is_tuple,
    float64_devices,
    gpu,
    lazy_params,
    requires_gpu,
    skip_float64_on_single_precision_arrays,
)

import abtem
from abtem.core.axes import EnergyAxis, OrdinalAxis, ScanAxis
from abtem.core.backend import asnumpy, copy_to_device, cp, get_array_module
from abtem.core.energy import energy2wavelength
from abtem.core.utils import get_dtype, safe_ceiling_int
from abtem.measurements import (
    DiffractionPatterns,
    Images,
    IndexedDiffractionPatterns,
    MeasurementsEnsemble,
    PolarMeasurements,
    RealSpaceLineProfiles,
    _apply_convolve_2d_on_axes,
    _gaussian_kernel_2d,
    _gaussian_kernels_1d,
    _interpolate_stack,
    _on_device_of,
    _scan_sampling,
    _scan_shape,
)
from abtem.waves import Probe


def test_scanned_measurement_type():
    array = np.zeros((10, 10, 10, 10, 10))

    ensemble_axes_metadata = [
        ScanAxis(_main=False),
        OrdinalAxis(values=(1,) * 10),
        ScanAxis(),
    ]
    measurement = DiffractionPatterns(
        array,
        sampling=0.1,
        ensemble_axes_metadata=ensemble_axes_metadata,
        metadata={"energy": 100e3},
    )
    assert isinstance(
        measurement.integrate_radial(inner=0, outer=10), RealSpaceLineProfiles
    )

    ensemble_axes_metadata = [OrdinalAxis(values=(1,) * 10), ScanAxis(), ScanAxis()]
    measurement = DiffractionPatterns(
        array,
        sampling=0.1,
        ensemble_axes_metadata=ensemble_axes_metadata,
        metadata={"energy": 100e3},
    )
    assert isinstance(measurement.integrate_radial(inner=0, outer=10), Images)

    ensemble_axes_metadata = [ScanAxis(), ScanAxis(), OrdinalAxis(values=(1,) * 10)]
    measurement = DiffractionPatterns(
        array,
        sampling=0.1,
        ensemble_axes_metadata=ensemble_axes_metadata,
        metadata={"energy": 100e3},
    )
    # Scan axes ahead of another ensemble axis still become the image axes.
    images = measurement.integrate_radial(inner=0, outer=10)
    assert isinstance(images, Images)
    assert images.shape == (10, 10, 10)
    assert isinstance(images.ensemble_axes_metadata[0], OrdinalAxis)


@lazy_params
@devices
def test_subsampled_scan_images_have_the_subsampled_scan_sampling(lazy, device):
    axes = [
        ScanAxis(label="x", sampling=0.5, offset=0.25),
        ScanAxis(label="y", sampling=0.4, offset=-0.2),
    ]
    array = np.random.default_rng(0).random((8, 9, 6, 6), dtype=np.float32)
    dp = DiffractionPatterns(
        copy_to_device(array, device),
        sampling=0.2,
        ensemble_axes_metadata=axes,
        metadata={"energy": 100e3},
    )
    if lazy:
        dp = dp.ensure_lazy(chunks=(3, 4, -1, -1))
    full = dp.integrate_radial(0, 10)
    items = (slice(None, None, 2), slice(1, None, 3))

    subsampled = dp[items]
    sub = subsampled.integrate_radial(0, 10)

    assert isinstance(sub, Images)
    assert sub.shape == (4, 3)
    assert sub.sampling == pytest.approx((1.0, 1.2))
    np.testing.assert_allclose(
        asnumpy(sub.compute().array), asnumpy(full.compute().array)[items], rtol=1e-6
    )
    for new_axis, axis, item, n, n_full in zip(
        subsampled.ensemble_axes_metadata, axes, items, (4, 3), (8, 9)
    ):
        np.testing.assert_allclose(
            new_axis.coordinates(n), np.asarray(axis.coordinates(n_full))[item]
        )


def _scanned_patterns(device, lazy):
    """Diffraction patterns of a scan of 8 by 9 positions (unequal, so a swapped
    axis fails), whose lazy chunks of 3 and 4 positions are crossed by a reversed
    axis."""
    axes = [
        ScanAxis(label="x", sampling=0.5, offset=0.25),
        ScanAxis(label="y", sampling=0.4, offset=-0.2),
    ]
    array = np.random.default_rng(0).random((8, 9, 6, 6), dtype=np.float32)
    dp = DiffractionPatterns(
        copy_to_device(array, device),
        sampling=0.2,
        ensemble_axes_metadata=axes,
        metadata={"energy": 100e3},
    )
    if lazy:
        dp = dp.ensure_lazy(chunks=(3, 4, -1, -1))
    return dp


_FULL = slice(None)
_REVERSED = slice(None, None, -1)

# (index of a reversed scan, index of the same positions in increasing order)
_REVERSED_SCANS = [
    ((_REVERSED,), (_FULL,)),
    ((_FULL, _REVERSED), (_FULL, _FULL)),
    ((_REVERSED, _REVERSED), (_FULL, _FULL)),
    ((np.arange(8)[::-1],), (_FULL,)),
    # every other position from the last: those of dp[:, 0::2] in reverse
    ((_FULL, slice(None, None, -2)), (_FULL, slice(0, None, 2))),
    ((_FULL, [7, 4, 1]), (_FULL, slice(1, 8, 3))),
]

_REDUCTIONS = {
    "integrate_radial": lambda dp: dp.integrate_radial(0, 20),
    "center_of_mass": lambda dp: dp.center_of_mass(),
    "integrated_center_of_mass": lambda dp: dp.integrated_center_of_mass(),
    "polar_integrate": lambda dp: dp.polar_binning(2, 4, 0, 20).integrate(
        radial_limits=(0, 20)
    ),
    "differentials": lambda dp: dp.polar_binning(1, 4, 0, 20).differentials(
        (0, 2), (1, 3)
    ),
    "to_image_ensemble": lambda dp: dp.polar_binning(2, 4, 0, 20).to_image_ensemble(),
}


@lazy_params
@devices
@pytest.mark.parametrize("reduction", _REDUCTIONS.values(), ids=_REDUCTIONS.keys())
@pytest.mark.parametrize("item, increasing", _REVERSED_SCANS)
def test_a_reversed_scan_reduces_to_the_images_of_the_same_positions_in_order(
    item, increasing, reduction, lazy, device
):
    dp = _scanned_patterns(device, lazy)

    reversed_images = reduction(dp[item])
    images = reduction(dp[increasing])

    assert type(reversed_images) is Images
    assert reversed_images.sampling == pytest.approx(images.sampling)
    expected = asnumpy(images.compute().array)
    np.testing.assert_allclose(
        asnumpy(reversed_images.compute().array),
        expected,
        rtol=0,
        atol=1e-6 * np.ptp(np.abs(expected)),
    )


@lazy_params
@devices
def test_a_reversed_line_scan_reduces_to_the_line_profile_in_order(lazy, device):
    dp = _scanned_patterns(device, lazy)[:, 3]

    profiles = dp[::-1].integrate_radial(0, 20)
    expected = asnumpy(dp.integrate_radial(0, 20).compute().array)

    assert type(profiles) is RealSpaceLineProfiles
    assert profiles.sampling == pytest.approx(0.5)
    np.testing.assert_allclose(
        asnumpy(profiles.compute().array),
        expected,
        rtol=0,
        atol=1e-6 * np.ptp(expected),
    )


@lazy_params
@devices
@pytest.mark.parametrize(
    "filtered",
    [
        lambda dp: dp.gaussian_source_size((0.6, 0.9)),
        lambda dp: dp.lorentzian_source_size((0.6, 0.9)),
        lambda dp: dp.polar_binning(2, 4, 0, 20).gaussian_source_size((0.6, 0.9)),
    ],
    ids=["gaussian", "lorentzian", "polar_gaussian"],
)
def test_a_source_size_filters_a_reversed_scan_in_its_own_order(filtered, lazy, device):
    dp = _scanned_patterns(device, lazy)
    item = (_REVERSED, _REVERSED)

    reversed_result = filtered(dp[item])
    expected = asnumpy(filtered(dp).compute().array)[item]

    assert reversed_result.ensemble_axes_metadata[0].sampling == pytest.approx(-0.5)
    # a convolution sums the same terms in the reverse order, which float32
    # rounding shows at a few 1e-7 of the range
    np.testing.assert_allclose(
        asnumpy(reversed_result.compute().array),
        expected,
        rtol=0,
        atol=1e-5 * np.ptp(expected),
    )


@devices
@pytest.mark.parametrize("item", [(_REVERSED,), (_FULL, _REVERSED)])
def test_poisson_noise_per_area_of_a_reversed_scan_has_the_dose_of_the_scan(
    item, device
):
    dp = _scanned_patterns(device, lazy=False)
    dose_per_area = 1e6

    counts = asnumpy(dp[item].poisson_noise(dose_per_area=dose_per_area, seed=0).array)
    expected = float(asnumpy(dp.array).sum()) * dose_per_area * 0.5 * 0.4

    assert counts.sum() == pytest.approx(expected, rel=10 / np.sqrt(expected))


@settings(max_examples=5)
@given(data=st.data())
@lazy_params
@devices
@pytest.mark.parametrize(
    "measurement",
    [
        abtem_st.images,
        abtem_st.line_profiles,
        abtem_st.diffraction_patterns,
        abtem_st.polar_measurements,
    ],
)
def test_add_subtract(data, measurement, lazy, device):
    # Every operator goes through ArrayObject._arithmetic, so the operators are
    # looped here; the measurement class decides _copy_kwargs and the
    # compatibility check.
    measurement = data.draw(measurement(lazy=lazy, device=device))
    # A second operand distinct from the first, b = 2a + 1 (>= 1, so safe to
    # divide by), so that no two of +, -, *, / can give the same result.
    other = measurement.__class__(
        **{
            **measurement._copy_kwargs(exclude=("array",)),
            "array": measurement.array * 2 + 1,
        }
    )
    # compute() replaces a lazy object's array in place, so take the oracle
    # values from copies: computing the operands themselves would make the
    # operations below run eagerly even when lazy=True.
    a = asnumpy(measurement.copy().compute().array)
    b = asnumpy(other.copy().compute().array)

    for name in ("add", "sub", "mul", "truediv"):
        new_measurement = getattr(measurement, f"__{name}__")(other)
        assert new_measurement.array is not measurement.array, name
        assert new_measurement.is_lazy == lazy, name

        # Oracle: the same elementwise operation on the plain numpy arrays.
        expected = getattr(operator, name)(np.asarray(a, dtype=np.float64), b)
        np.testing.assert_allclose(
            asnumpy(new_measurement.compute().array), expected, rtol=1e-6, err_msg=name
        )
        # Not in place: the left operand is left untouched.
        np.testing.assert_array_equal(
            asnumpy(measurement.copy().compute().array), a, err_msg=name
        )

        # In place: an eager measurement is updated in its own array, and a lazy
        # one is refused rather than silently replaced by a new lazy object.
        target = measurement.copy()
        if lazy:
            with pytest.raises(RuntimeError, match="inplace"):
                getattr(target, f"__i{name}__")(other)
            continue
        result = getattr(target, f"__i{name}__")(other)
        assert result.array is target.array, name
        np.testing.assert_allclose(
            asnumpy(target.array), expected, rtol=1e-6, err_msg=name
        )


@lazy_params
@devices
@pytest.mark.parametrize(
    "scalar_type", ["python", "numpy_float64", "numpy_float32", "0d_array"]
)
def test_reflected_arithmetic_with_a_scalar(scalar_type, lazy, device):
    # Oracle: the same operation with the scalar on the left of the plain array.
    # The array is not symmetric under any of the operations, so a reflected
    # operation computed in the forward order (`2 / m` as `m / 2`) fails.
    xp = get_array_module(device)
    host_scalar = {
        "python": 2.0,
        "numpy_float64": np.float64(1.5),
        "numpy_float32": np.float32(3.0),
        "0d_array": np.asarray(2.0),
    }[scalar_type]
    scalar = xp.asarray(host_scalar) if scalar_type == "0d_array" else host_scalar
    array = np.array([[1.0, 2.0, 4.0], [8.0, 0.5, 0.25]], dtype=get_dtype())
    measurement = Images(
        da.from_array(array, chunks=(1, 3)) if lazy else array, sampling=(0.1, 0.2)
    ).copy_to_device(device)

    for op in ("add", "sub", "mul", "truediv", "pow"):
        result = getattr(operator, op)(scalar, measurement)

        assert isinstance(result, Images), op
        assert result.is_lazy == lazy, op
        expected = getattr(operator, op)(host_scalar, array)
        np.testing.assert_allclose(
            asnumpy(result.compute().array),
            expected,
            rtol=1e-6,
            atol=1e-6 * np.abs(expected).max(),
            err_msg=op,
        )


@devices
def test_numpy_scalar_on_the_left_of_a_measurement_without_base_axes(device):
    # MeasurementsEnsemble has no base axes, so NumPy's coercion through
    # __len__/__getitem__ would succeed and build an object array; a NumPy scalar
    # on the left must defer to the reflected operators instead.
    array = np.array([[1.0, 2.0, 4.0], [8.0, 0.5, 0.25]], dtype=get_dtype())
    ensemble = MeasurementsEnsemble(
        array,
        ensemble_axes_metadata=[
            OrdinalAxis(values=(0, 1)),
            OrdinalAxis(values=(0, 1, 2)),
        ],
    ).copy_to_device(device)
    for op in (operator.mul, operator.truediv, operator.add, operator.sub):
        result = op(np.float64(2.0), ensemble)
        assert isinstance(result, MeasurementsEnsemble)
        assert_array_matches_device(result.array, device)
        np.testing.assert_allclose(asnumpy(result.array), op(2.0, array), rtol=1e-6)


def test_unsupported_left_operand_raises_type_error():
    # A reflected operator declines an operand it does not support, so Python
    # raises its own TypeError rather than the measurement raising another error.
    measurement = Images(np.ones((2, 3)), sampling=0.1)
    for op in ("add", "sub", "mul", "truediv", "pow"):
        with pytest.raises(TypeError, match="unsupported operand"):
            getattr(operator, op)(object(), measurement)


@lazy_params
@devices
def test_dask_array_on_the_left_of_a_measurement(lazy, device):
    # Oracle: the same operation on the plain arrays. The two operands differ in
    # every element, so an operation computed in the forward order fails for
    # sub, truediv and pow. The result is lazy whenever either operand is.
    left = np.array([[3.0, 1.0, 2.0], [5.0, 7.0, 11.0]], dtype=get_dtype())
    array = np.array([[1.0, 2.0, 4.0], [8.0, 0.5, 0.25]], dtype=get_dtype())
    measurement = Images(
        da.from_array(array, chunks=(1, 3)) if lazy else array, sampling=(0.1, 0.2)
    ).copy_to_device(device)
    dask_left = copy_to_device(da.from_array(left, chunks=(1, 3)), device)

    for op in ("add", "sub", "mul", "truediv", "pow"):
        result = getattr(operator, op)(dask_left, measurement)

        assert isinstance(result, Images), op
        assert result.is_lazy, op
        computed = result.compute().array
        assert_array_matches_device(computed, device)
        expected = getattr(operator, op)(
            left.astype(np.float64), array.astype(np.float64)
        )
        np.testing.assert_allclose(
            asnumpy(computed),
            expected,
            rtol=1e-6,
            atol=1e-6 * np.abs(expected).max(),
            err_msg=op,
        )


@lazy_params
@devices
def test_builtin_sum_of_measurements(lazy, device):
    # sum() starts from the integer 0, so it needs 0 + m.
    arrays = [np.full((2, 3), value, dtype=get_dtype()) for value in (1.0, 2.0, 4.0)]
    measurements = [
        Images(
            da.from_array(array, chunks=(1, 3)) if lazy else array, sampling=0.1
        ).copy_to_device(device)
        for array in arrays
    ]

    result = sum(measurements)

    assert isinstance(result, Images)
    assert result.is_lazy == lazy
    np.testing.assert_array_equal(asnumpy(result.compute().array), sum(arrays))


def test_measurement_as_a_map_blocks_keyword_argument():
    # dask reads the ndim of any argument it takes for array-like, and a
    # measurement must not look array-like to it.
    x = da.ones((4, 4), chunks=2)
    images = Images(np.ones((4, 4)), sampling=0.1)
    result = x.map_blocks(lambda block, images=None: block * 2, images=images)
    np.testing.assert_array_equal(result.compute(), 2 * np.ones((4, 4)))


@lazy_params
@devices
@pytest.mark.parametrize("form", ["forward", "reflected", "in_place"])
@pytest.mark.parametrize(
    "operand_type",
    [
        "numpy_float64",
        "numpy_int64",
        "0d_numpy_array",
        "0d_device_array",
        "numpy_float64_array",
    ],
)
def test_arithmetic_with_a_numpy_or_device_operand(operand_type, form, lazy, device):
    # Oracle: the same operation on the plain arrays in double precision. NumPy
    # promotes a single-precision measurement to double with any of these
    # operands; the torch backend holds single precision only and must give the
    # single-precision result instead, eager and lazy alike. An in-place
    # operation keeps single precision on every backend, and refuses a lazy
    # measurement rather than silently returning a new (lazy) object.
    in_place, reflected = form == "in_place", form == "reflected"
    xp = get_array_module(device)
    host_operand = {
        "numpy_float64": np.float64(-0.5),
        "numpy_int64": np.int64(3),
        "0d_numpy_array": np.asarray(2.0),
        "0d_device_array": np.asarray(2.0, dtype=get_dtype()),
        # Broadcasts along the last axis, which is 3 long and the other 2.
        "numpy_float64_array": np.array([0.5, 2.0, 4.0]),
    }[operand_type]
    operand = (
        xp.asarray(host_operand) if operand_type == "0d_device_array" else host_operand
    )
    array = np.array([[1.0, 2.0, 4.0], [8.0, 0.5, 0.25]], dtype=get_dtype())

    for op in ("add", "sub", "mul", "truediv"):
        # A fresh measurement for each operator: an in-place one changes it.
        measurement = Images(
            da.from_array(array, chunks=(1, 3)) if lazy else array.copy(),
            sampling=(0.1, 0.2),
        ).copy_to_device(device)

        if in_place and lazy:
            with pytest.raises(RuntimeError, match="inplace"):
                getattr(operator, "i" + op)(measurement, operand)
            continue

        operands = (operand, measurement) if reflected else (measurement, operand)
        result = getattr(operator, ("i" if in_place else "") + op)(*operands)

        assert isinstance(result, Images), op
        assert result.is_lazy == lazy, op
        computed = result.compute().array
        assert_array_matches_device(computed, device)
        if in_place or device == "mps":
            assert asnumpy(computed).dtype == get_dtype(), op
        host_operands = (
            array.astype(np.float64),
            np.asarray(host_operand, np.float64),
        )
        expected = getattr(operator, op)(
            *(host_operands[::-1] if reflected else host_operands)
        )
        np.testing.assert_allclose(
            asnumpy(computed),
            expected,
            rtol=1e-6,
            atol=1e-6 * np.abs(expected).max(),
            err_msg=op,
        )


@requires_gpu
@lazy_params
@pytest.mark.parametrize(
    "operand_type, reflected",
    [
        ("array", False),
        ("array", True),
        ("dask_array", False),
        ("dask_array", True),
        # The reflected pair of two measurements is the forward pair with the
        # devices swapped, which the device parameter covers.
        ("measurement", False),
        ("lazy_measurement", False),
    ],
)
@pytest.mark.parametrize("device", ["gpu", "cpu"])
def test_arithmetic_between_cpu_and_gpu_data_gives_the_gpu_result(
    device, operand_type, reflected, lazy
):
    # The operand is on the other device. CuPy refuses NumPy arrays, so the side
    # on the host is moved to the device: the pair gives the same GPU result in
    # either order, eager or lazy.
    other_device = "cpu" if device == "gpu" else "gpu"
    array = np.array([[1.0, 2.0, 4.0], [8.0, 0.5, 0.25]], dtype=get_dtype())
    measurement = Images(
        da.from_array(array, chunks=(1, 3)) if lazy else array.copy(),
        sampling=(0.1, 0.2),
    ).copy_to_device(device)
    operand_array = (
        da.from_array(array, chunks=(1, 3))
        if operand_type in ("dask_array", "lazy_measurement")
        else array.copy()
    )
    if operand_type.endswith("measurement"):
        operand = Images(operand_array, sampling=(0.1, 0.2)).copy_to_device(
            other_device
        )
    else:
        operand = copy_to_device(operand_array, other_device)

    operands = (operand, measurement) if reflected else (measurement, operand)
    result = operator.add(*operands)

    assert isinstance(result, Images)
    lazy_operand = operand_type in ("dask_array", "lazy_measurement")
    assert result.is_lazy == (lazy or lazy_operand)
    computed = result.compute().array
    assert_array_matches_device(computed, "gpu")
    np.testing.assert_array_equal(asnumpy(computed), 2 * array)


@given(data=st.data())
@devices
def test_reduce(data, device):
    # The measurement is drawn lazy and reduced both as it is and after computing
    # it, so that both branches of _reduction run. Oracle: the NumPy reduction of
    # the computed array in double precision.
    measurement = data.draw(
        st.one_of(
            *(
                strategy(lazy=True, device=device)
                for strategy in (
                    abtem_st.images,
                    abtem_st.line_profiles,
                    abtem_st.diffraction_patterns,
                    abtem_st.polar_measurements,
                )
            )
        )
    )
    num_ensemble_axes = len(measurement.ensemble_shape)
    axes = tuple(
        data.draw(
            st.lists(
                st.integers(min_value=0, max_value=max(num_ensemble_axes - 1, 0)),
                max_size=num_ensemble_axes,
                unique=True,
            )
        )
    )

    eager = measurement.copy().compute()
    array = np.asarray(asnumpy(eager.array), dtype=np.float64)
    for method in ("sum", "mean", "std"):
        # The data lie in [0, 1), so 1e-5 is far below any wrong-axis reduction.
        expected = getattr(np, method)(array, axis=axes)
        for source in (measurement, eager):
            case = f"{method}, lazy={source.is_lazy}"
            reduced = getattr(source, method)(axes)
            assert type(reduced) is type(measurement), case
            assert reduced.is_lazy == source.is_lazy, case
            assert len(reduced.ensemble_axes_metadata) == num_ensemble_axes - len(
                axes
            ), case
            np.testing.assert_allclose(
                asnumpy(reduced.compute().array),
                expected,
                rtol=1e-5,
                atol=1e-5,
                err_msg=case,
            )


@composite
def gpts_or_sampling(draw):
    return draw(
        st.one_of(
            st.fixed_dictionaries({"gpts": abtem_st.gpts(), "sampling": st.none()}),
            st.fixed_dictionaries({"gpts": st.none(), "sampling": abtem_st.sampling()}),
        )
    )


@given(data=st.data(), gpts_or_sampling=gpts_or_sampling())
@lazy_params
@devices
@pytest.mark.parametrize("method", ["spline", "fft"])
def test_interpolate_images(data, gpts_or_sampling, lazy, device, method):
    measurement = data.draw(abtem_st.images(lazy=lazy, device=device))
    interpolated = measurement.interpolate(**gpts_or_sampling, method=method)
    assert np.allclose(interpolated.extent, measurement.extent)
    if gpts_or_sampling["gpts"]:
        assert interpolated.base_shape == ensure_is_tuple(gpts_or_sampling["gpts"], 2)
    elif gpts_or_sampling["sampling"]:
        sampling = ensure_is_tuple(gpts_or_sampling["sampling"], 2)
        adjusted_sampling = tuple(
            l / safe_ceiling_int(l / d) for d, l in zip(sampling, measurement.extent)
        )
        assert np.allclose(interpolated.sampling, adjusted_sampling)


@given(
    data=st.data(),
    tile=st.tuples(
        st.integers(min_value=1, max_value=3), st.integers(min_value=1, max_value=3)
    ),
)
@lazy_params
@devices
def test_tile_images(data, tile, lazy, device):
    measurement = data.draw(abtem_st.images(lazy=lazy, device=device))
    tiled = measurement.tile(tile)
    assert np.allclose(np.array(measurement.extent) * tile, tiled.extent)
    assert (
        tuple(n * t for n, t in zip(measurement.base_shape, tile)) == tiled.base_shape
    )


def _sigma_strategy(max_value=5.0):
    """Physical-unit sigma/half-width, either exactly 0.0 or a "sensible"
    nonzero float.

    Excludes hypothesis' extreme near-zero (but nonzero) floats -- e.g.
    ~1e-300 -- which are physically indistinguishable from zero at any sane
    pixel sampling, provide no additional test coverage over the sigma=0.0
    case the filters already special-case, and can silently underflow to 0
    when squared (``sigma**2`` for such a value is smaller than the
    smallest representable float64), which previously raised a bare
    ZeroDivisionError deep inside the Gaussian kernel construction.
    """
    return st.one_of(st.just(0.0), st.floats(min_value=1e-6, max_value=max_value))


@composite
def sigma(draw, max_value=5.0):
    sigma = _sigma_strategy(max_value)
    return draw(st.one_of(st.tuples(sigma, sigma), sigma))


# Anisotropic pixel sampling (x != y), so that applying a sigma/sampling
# component to the wrong image axis changes the result.
_anisotropic_sampling = st.tuples(
    st.floats(min_value=0.02, max_value=0.05),
    st.floats(min_value=0.06, max_value=0.1),
)

# Binary-exact anisotropic sampling for the Lorentzian-family tests: with
# half-widths chosen as (multiple of 0.5 px) x sampling, the documented
# truncation window (``truncate`` half-widths along each axis) ends exactly on
# a pixel, so the reference kernel below is unambiguous.
_LORENTZIAN_SAMPLING = (0.125, 0.0625)
_lorentzian_hw_pixels = st.sampled_from([0.0, 0.5, 1.5, 2.5])

# How each filter's documented `boundary` maps onto scipy.ndimage's `mode`
# ('periodic' wraps around; every filter's 'reflect' reflects about the edge
# of the last pixel, which is scipy's 'reflect').
_BOUNDARY_TO_SCIPY = {"periodic": "wrap", "reflect": "reflect", "constant": "constant"}


def _with_sampling(measurement, sampling):
    return Images(
        array=measurement.array,
        sampling=sampling,
        ensemble_axes_metadata=measurement.ensemble_axes_metadata,
        metadata=measurement.metadata,
    )


def _as_float64(measurement):
    return np.asarray(asnumpy(measurement.compute().array), dtype=np.float64)


def _assert_matches_reference(result, expected, rel=1e-5):
    """Compare with a tolerance relative to the reference signal's peak, so
    the tolerance can never exceed the signal itself (a zero image fails)."""
    result = np.asarray(asnumpy(result), dtype=np.float64)
    scale = np.abs(expected).max()
    assert scale > 0
    np.testing.assert_allclose(result, expected, rtol=0, atol=rel * scale)


def _analytic_lorentzian_kernel(hw_pixels, truncate=10.0):
    """The Lorentzian kernel as documented by ``Images.lorentzian_filter``:

        L(x, y) = 1 / (1 + (x/γ_x)² + (y/γ_y)²),   γ = HWHM in pixels,

    truncated at ``truncate`` half-widths along each axis and normalized to
    unit sum; the γ → 0 limit along an axis is a delta along that axis.
    """
    terms = []
    for axis, hw in enumerate(hw_pixels):
        radius = int(round(truncate * hw))
        assert radius == truncate * hw, "choose hw so the window ends on a pixel"
        x = np.arange(-radius, radius + 1, dtype=np.float64)
        shape = (-1, 1) if axis == 0 else (1, -1)
        terms.append(((x / hw) ** 2 if hw > 0 else x * 0.0).reshape(shape))
    kernel = 1.0 / (1.0 + terms[0] + terms[1])
    return kernel / kernel.sum()


def _scipy_gaussian_kernel(sigma_pixels):
    """scipy.ndimage's own (truncate=4) 2-D Gaussian kernel, obtained as the
    impulse response of scipy.ndimage.gaussian_filter on a delta that fits
    the whole kernel."""
    radii = [int(4.0 * s + 0.5) for s in sigma_pixels]
    delta = np.zeros([2 * r + 1 for r in radii])
    delta[radii[0], radii[1]] = 1.0
    return scipy.ndimage.gaussian_filter(delta, sigma_pixels, mode="constant")


def _convolve_base_axes(array, kernel_2d, mode):
    """Reference convolution over the two trailing (image) axes, with ``mode``
    named as in scipy.ndimage: the image is extended by the kernel radius with
    numpy.pad and convolved directly. (scipy.ndimage.convolve itself reads
    past its buffer with mode='reflect' once the kernel is several times
    larger than an image axis: 9.6e-315 for a 17-tap kernel on 2 pixels.)"""
    pad_mode = {"wrap": "wrap", "reflect": "symmetric", "constant": "constant"}[mode]
    radii = [n // 2 for n in kernel_2d.shape]
    padded = np.pad(
        array, [(0, 0)] * (array.ndim - 2) + [(r, r) for r in radii], mode=pad_mode
    )
    kernel = kernel_2d.reshape((1,) * (array.ndim - 2) + kernel_2d.shape)
    return scipy.signal.convolve(padded, kernel, mode="valid", method="direct")


@given(
    data=st.data(),
    sigma=sigma(),
    sampling=_anisotropic_sampling,
    boundary=st.sampled_from(["periodic", "reflect", "constant"]),
)
@lazy_params
@devices
def test_gaussian_filter_images(data, sigma, sampling, boundary, lazy, device):
    measurement = _with_sampling(
        data.draw(abtem_st.images(lazy=lazy, device=device)), sampling
    )
    try:
        filtered = measurement.gaussian_filter(sigma, boundary=boundary).compute()
    except OSError:
        pytest.skip(
            "Known CuPy error, but only reproducible in pytest https://github.com/cupy/cupy/issues/8218"
        )
    original = _as_float64(measurement)

    # Oracle: scipy.ndimage.gaussian_filter, with sigma converted from Å to
    # pixels separately along x (axis -2) and y (axis -1) and no smoothing
    # across the ensemble axes.
    sigma_x, sigma_y = ensure_is_tuple(sigma, 2)
    sigma_pixels = (0.0,) * (original.ndim - 2) + (
        sigma_x / sampling[0],
        sigma_y / sampling[1],
    )
    expected = scipy.ndimage.gaussian_filter(
        original, sigma_pixels, mode=_BOUNDARY_TO_SCIPY[boundary]
    )
    _assert_matches_reference(filtered.array, expected)


@given(
    data=st.data(),
    hw_pixels=st.tuples(_lorentzian_hw_pixels, _lorentzian_hw_pixels),
    boundary=st.sampled_from(["periodic", "reflect", "constant"]),
)
@lazy_params
@devices
def test_lorentzian_filter_images(data, hw_pixels, boundary, lazy, device):
    measurement = _with_sampling(
        data.draw(abtem_st.images(lazy=lazy, device=device)), _LORENTZIAN_SAMPLING
    )
    half_width = tuple(h * d for h, d in zip(hw_pixels, _LORENTZIAN_SAMPLING))
    try:
        filtered = measurement.lorentzian_filter(
            half_width, boundary=boundary
        ).compute()
    except OSError:
        pytest.skip(
            "Known CuPy error, but only reproducible in pytest https://github.com/cupy/cupy/issues/8218"
        )
    original = _as_float64(measurement)

    # Oracle: direct (scipy.ndimage) convolution with the analytic kernel.
    expected = _convolve_base_axes(
        original,
        _analytic_lorentzian_kernel(hw_pixels),
        mode=_BOUNDARY_TO_SCIPY[boundary],
    )
    _assert_matches_reference(filtered.array, expected)


@given(
    data=st.data(),
    sigma_pixels=st.tuples(
        st.floats(min_value=0.0, max_value=3.0), st.floats(min_value=0.0, max_value=3.0)
    ),
    hw_pixels=st.tuples(_lorentzian_hw_pixels, _lorentzian_hw_pixels),
    boundary=st.sampled_from(["periodic", "reflect"]),
)
@lazy_params
@devices
def test_voigtian_filter_images(data, sigma_pixels, hw_pixels, boundary, lazy, device):
    measurement = _with_sampling(
        data.draw(abtem_st.images(lazy=lazy, device=device)), _LORENTZIAN_SAMPLING
    )
    sigma = tuple(s * d for s, d in zip(sigma_pixels, _LORENTZIAN_SAMPLING))
    half_width = tuple(h * d for h, d in zip(hw_pixels, _LORENTZIAN_SAMPLING))
    try:
        filtered = measurement.voigtian_filter(
            sigma, half_width, boundary=boundary
        ).compute()
    except OSError:
        pytest.skip(
            "Known CuPy error, but only reproducible in pytest https://github.com/cupy/cupy/issues/8218"
        )
    original = _as_float64(measurement)

    # Oracle: a single convolution with the Voigt kernel, built as the full
    # linear convolution of the Gaussian and Lorentzian kernels. Both kernels
    # are symmetric, so a periodic or mirrored extension of the image stays
    # periodic or mirrored after the first filter, and the two filters in turn
    # equal the one convolution. (Not so for a constant boundary.)
    voigt_kernel = scipy.signal.convolve2d(
        _scipy_gaussian_kernel(sigma_pixels), _analytic_lorentzian_kernel(hw_pixels)
    )
    expected = _convolve_base_axes(
        original, voigt_kernel, mode=_BOUNDARY_TO_SCIPY[boundary]
    )
    _assert_matches_reference(filtered.array, expected)


@devices
def test_lorentzian_family_reflect_with_a_kernel_larger_than_the_chunked_image(
    device,
):
    # Regression: eager 'reflect' padded with numpy's 'reflect' (about the last
    # pixel centre, scipy's 'mirror') while the lazy halo used dask's 'reflect'
    # (about the pixel edge). The kernel radius (25 px)
    # exceeds the 16 x 20 image and the halo exceeds the 8 x 10 chunks, so the
    # mirrored extension has to continue past one reflection. Oracle: direct
    # convolution of the image mirrored about its edges (_convolve_base_axes).
    sampling, hw_pixels, sigma_pixels = _LORENTZIAN_SAMPLING, (2.5, 2.5), (1.0, 2.0)
    half_width = tuple(h * d for h, d in zip(hw_pixels, sampling))
    sigma = tuple(s * d for s, d in zip(sigma_pixels, sampling))
    array = np.random.default_rng(1).random((16, 20))
    # the configured precision (float32 on Metal), the oracle stays in float64
    image = array.astype(get_dtype(complex=False))

    lorentzian = _analytic_lorentzian_kernel(hw_pixels)
    voigt = scipy.signal.convolve2d(_scipy_gaussian_kernel(sigma_pixels), lorentzian)
    expected = {
        "lorentzian": _convolve_base_axes(array, lorentzian, mode="reflect"),
        "voigtian": _convolve_base_axes(array, voigt, mode="reflect"),
    }
    expected["pseudo_voigtian"] = 0.5 * expected["lorentzian"] + 0.5 * (
        scipy.ndimage.gaussian_filter(array, sigma_pixels, mode="reflect")
    )

    for lazy in (False, True):
        images = Images(
            da.from_array(image, chunks=(8, 10)) if lazy else image, sampling=sampling
        )
        images = images.copy_to_device(device)
        filtered = {
            "lorentzian": images.lorentzian_filter(half_width, boundary="reflect"),
            "voigtian": images.voigtian_filter(sigma, half_width, boundary="reflect"),
            "pseudo_voigtian": images.pseudo_voigtian_filter(
                sigma, half_width, eta=0.5, boundary="reflect"
            ),
        }
        for name, result in filtered.items():
            # Measured: 2e-8 of the peak; before the fix 4e-2 eager, 3e-3 lazy.
            _assert_matches_reference(
                result.compute().array, expected[name], rel=1e-5
            )


def test_images_coordinates_spaced_by_sampling():
    # Pixel i of a periodic image with sampling s sits at i * s; the last
    # pixel is one sampling short of the extent, not at the extent.
    images = Images(np.zeros((4, 5)), sampling=(0.5, 0.2))
    x, y = images.coordinates
    assert np.allclose(x, [0.0, 0.5, 1.0, 1.5])
    assert np.allclose(y, [0.0, 0.2, 0.4, 0.6, 0.8])


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_lorentzian_filter_respects_precision_config(precision):
    """The Lorentzian family of filters must honour ``abtem.config['precision']``.

    The kernel is built via :func:`_lorentzian_kernel_2d`, which queries the
    config — and the output dtype must match the configured precision rather
    than being silently downcast to float32. Regression for a bug where the
    kernel was hardcoded to ``np.float32``.
    """
    expected_dtype = np.dtype(precision)
    n = 21
    with abtem.config.set({"precision": precision}):
        arr = np.zeros((n, n), dtype=expected_dtype)
        arr[n // 2, n // 2] = 1.0
        images = Images(arr, sampling=(0.1, 0.1))

        out_l = images.lorentzian_filter(0.3).array
        out_v = images.voigtian_filter(0.2, 0.3).array
        out_pv = images.pseudo_voigtian_filter(0.2, 0.3, eta=0.5).array

    assert out_l.dtype == expected_dtype, (
        f"lorentzian_filter: got {out_l.dtype}, expected {expected_dtype}"
    )
    assert out_v.dtype == expected_dtype, (
        f"voigtian_filter: got {out_v.dtype}, expected {expected_dtype}"
    )
    assert out_pv.dtype == expected_dtype, (
        f"pseudo_voigtian_filter: got {out_pv.dtype}, expected {expected_dtype}"
    )


@pytest.mark.parametrize(
    "filter_name,kwargs",
    [
        ("lorentzian_filter", dict(half_width=0.5, truncate=10.0)),
        ("voigtian_filter", dict(gaussian_sigma=0.1, lorentzian_gamma=0.5)),
        (
            "pseudo_voigtian_filter",
            dict(gaussian_sigma=0.1, lorentzian_gamma=0.5, eta=0.5),
        ),
    ],
)
def test_lorentzian_family_filters_are_rotationally_symmetric(filter_name, kwargs):
    """
    Filtering a delta image with the Lorentzian family of filters must produce
    a rotationally-symmetric impulse response. A naively separable 1-D × 1-D
    Lorentzian would be several times brighter along the x and y axes than
    along the diagonal at the same radius, producing visible cross-shaped halos
    around sharp features. Regression for that bug.
    """
    # Square delta image with isotropic sampling
    n = 81
    arr = np.zeros((n, n), dtype=np.float32)
    arr[n // 2, n // 2] = 1.0
    images = Images(arr, sampling=(0.1, 0.1))

    out = getattr(images, filter_name)(**kwargs).array
    c = n // 2

    # Sample at several radii; compare on-axis vs along-diagonal at the same r.
    for r in (4, 8, 12, 20):
        d = int(round(r / np.sqrt(2)))  # so √2·d ≈ r
        ax_val = float(out[c, c + r])
        diag_val = float(out[c + d, c + d])
        ratio = ax_val / diag_val
        # True 2-D Lorentzian / Voigt is rotationally symmetric → ratio ≈ 1.
        # The old separable implementation gave ratio ≳ 3 at large r.
        assert 0.85 < ratio < 1.15, (
            f"{filter_name}: axis/diag ratio = {ratio:.3g} at r={r} "
            f"(ax={ax_val:.4g}, diag={diag_val:.4g}); kernel is not "
            "rotationally symmetric"
        )


def _unit_delta_image(shape=(64, 96), device="cpu"):
    """A unit delta on an anisotropically sampled grid, so each filter's
    output is its own (normalized) impulse response with peak << 1 but
    known exactly, and tolerances can be set relative to that peak."""
    array = np.zeros(shape, dtype=get_dtype(complex=False))
    array[shape[0] // 2, shape[1] // 2] = 1.0
    images = Images(array, sampling=_LORENTZIAN_SAMPLING)
    return images.to_gpu() if device == "gpu" else images


# Anisotropic widths in pixels; half-widths are multiples of 0.5 px so the
# Lorentzian truncation window ends on a pixel (see _analytic_lorentzian_kernel).
_LIMIT_SIGMA_PIXELS = (2.0, 1.25)
_LIMIT_HW_PIXELS = (1.5, 2.5)
_LIMIT_SIGMA = tuple(s * d for s, d in zip(_LIMIT_SIGMA_PIXELS, _LORENTZIAN_SAMPLING))
_LIMIT_HW = tuple(h * d for h, d in zip(_LIMIT_HW_PIXELS, _LORENTZIAN_SAMPLING))


def _reference_impulse_response(kernel, shape=(64, 96)):
    delta = np.zeros(shape)
    delta[shape[0] // 2, shape[1] // 2] = 1.0
    return scipy.ndimage.convolve(delta, kernel, mode="wrap")


@devices
def test_voigtian_filter_matches_convolved_kernels(device):
    """The Voigt impulse response must equal the numerical (linear)
    convolution of the Gaussian and the Lorentzian kernels."""
    out = _unit_delta_image(device=device).voigtian_filter(_LIMIT_SIGMA, _LIMIT_HW)
    voigt_kernel = scipy.signal.convolve2d(
        _scipy_gaussian_kernel(_LIMIT_SIGMA_PIXELS),
        _analytic_lorentzian_kernel(_LIMIT_HW_PIXELS),
    )
    _assert_matches_reference(out.array, _reference_impulse_response(voigt_kernel))


@devices
def test_voigtian_filter_pure_gaussian_limit(device):
    """voigtian_filter with lorentzian_gamma=0 must be a pure Gaussian."""
    out = _unit_delta_image(device=device).voigtian_filter(_LIMIT_SIGMA, 0.0)
    expected = _reference_impulse_response(_scipy_gaussian_kernel(_LIMIT_SIGMA_PIXELS))
    _assert_matches_reference(out.array, expected)


@devices
def test_voigtian_filter_pure_lorentzian_limit(device):
    """voigtian_filter with gaussian_sigma=0 must be a pure Lorentzian."""
    out = _unit_delta_image(device=device).voigtian_filter(0.0, _LIMIT_HW)
    expected = _reference_impulse_response(_analytic_lorentzian_kernel(_LIMIT_HW_PIXELS))
    _assert_matches_reference(out.array, expected)


@pytest.mark.parametrize("eta", [0.0, 0.3, 1.0])
@devices
def test_pseudo_voigtian_filter_mixes_components(eta, device):
    """pseudo_voigtian_filter = (1 - eta) * Gaussian + eta * Lorentzian
    (Nguyen et al. 2014), including the pure limits eta = 0 and eta = 1."""
    out = _unit_delta_image(device=device).pseudo_voigtian_filter(
        _LIMIT_SIGMA, _LIMIT_HW, eta=eta
    )
    gaussian = _reference_impulse_response(_scipy_gaussian_kernel(_LIMIT_SIGMA_PIXELS))
    lorentzian = _reference_impulse_response(
        _analytic_lorentzian_kernel(_LIMIT_HW_PIXELS)
    )
    _assert_matches_reference(out.array, (1 - eta) * gaussian + eta * lorentzian)


# Maps _apply_convolve_2d_on_axes' internal mode names onto the
# scipy.ndimage mode that defines the same boundary extension.
_CONVOLVE_MODE_TO_SCIPY = {
    "wrap": "wrap",
    "symmetric": "reflect",
    "constant": "constant",
    "reflect": "mirror",
}


@pytest.mark.parametrize("mode", list(_CONVOLVE_MODE_TO_SCIPY))
def test_convolve_handles_kernel_radius_larger_than_axis(mode):
    """_apply_convolve_2d_on_axes must stay exact -- and not blow up memory --
    when the kernel radius (sigma / sampling) vastly exceeds the array's own
    axis length along the filtered axes, for *every* boundary mode.

    This is exactly the shape gaussian_source_size hits for a small scan
    grid smoothed with a much finer sampling than the scan step (e.g. a
    handful of scan positions with sub-pixel-scale sampling and sigma of a
    few sampling units): the physical-to-pixel sigma conversion then yields
    a kernel radius far larger than the scan axis itself.

    Padding the array by that radius scales the padded axis -- and
    multiplicatively every other axis of the buffer -- by orders of
    magnitude; on GPU this produced a CuPy OutOfMemoryError trying to
    allocate tens of GB for an array whose raw data was a few KB. Each mode
    now has a route whose cost is bounded by the array instead: no padding
    at all for "wrap", one period of the mirrored signal for "reflect" and
    "symmetric", and dropping the unreachable taps for "constant".

    These helpers are backend-agnostic (they dispatch via
    get_array_module), so this runs on CPU without a GPU while exercising
    the same code GPU calls run.
    """
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(0)
    # Mimics a DiffractionPatterns array: 2 small scan axes + 2 base axes.
    array = rng.random((3, 4, 16, 16)).astype(np.float64)

    # sigma=1.7 physical units at sampling=0.01 -> ~170 px sigma -> radius
    # ~680, vastly larger than the scan axes' own length of 3 and 4.
    sigma_pixels = 1.7 / 0.01
    kernels_1d = _gaussian_kernels_1d((sigma_pixels, sigma_pixels))
    assert kernels_1d[0].shape[0] > 10 * array.shape[0]

    cval = 2.5 if mode == "constant" else 0.0
    got = _apply_convolve_2d_on_axes(
        array, None, axes=(0, 1), mode=mode, cval=cval, kernels_1d=kernels_1d
    )
    expected = gaussian_filter(
        array,
        sigma=(sigma_pixels, sigma_pixels, 0.0, 0.0),
        mode=_CONVOLVE_MODE_TO_SCIPY[mode],
        cval=cval,
    )
    np.testing.assert_allclose(got, expected, atol=1e-6)


@pytest.mark.parametrize("mode", list(_CONVOLVE_MODE_TO_SCIPY))
def test_convolve_separable_kernels_match_dense_kernel(mode):
    """Passing the separable 1-D Gaussian kernels must be equivalent to
    passing their dense outer product.

    The 1-D form is what the filters actually use, so that kernel memory
    stays O(radius) rather than O(radius**2) -- the radius scales with
    sigma / sampling and can be far larger than the array itself.
    """
    rng = np.random.default_rng(0)
    array = rng.random((5, 7, 4)).astype(np.float64)

    kernels_1d = _gaussian_kernels_1d((1.7, 0.9))
    kernel_2d = _gaussian_kernel_2d((1.7, 0.9))

    separable = _apply_convolve_2d_on_axes(
        array, None, axes=(0, 1), mode=mode, cval=1.5, kernels_1d=kernels_1d
    )
    dense = _apply_convolve_2d_on_axes(
        array, kernel_2d, axes=(0, 1), mode=mode, cval=1.5
    )
    # Tolerance is set by the kernel dtype (abtem.config['precision'], float32
    # by default): the two representations sum the same weights in a different
    # order, so they agree only to kernel precision, not bitwise.
    np.testing.assert_allclose(separable, dense, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("boundary", ["periodic", "reflect", "constant"])
def test_filters_preserve_complex_images(boundary):
    """The filters must keep working on complex measurements.

    DiffractionPatterns.center_of_mass returns complex Images by default
    (real/imaginary hold the two CoM components), differential(
    return_complex=True) produces them, and integrate_gradient requires
    them -- so smoothing a complex image is an ordinary DPC/CoM step. The
    real-input FFTs (rfftn/irfftn) reject complex arrays, so the filters
    must dispatch to the full complex transforms instead.

    Each component must come back filtered exactly as if it had been
    filtered on its own.
    """
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(0)
    array = rng.random((16, 16)) + 1j * rng.random((16, 16))
    images = Images(array, sampling=0.1)

    sigma = 0.3
    filtered = images.gaussian_filter(sigma, boundary=boundary).array
    assert np.iscomplexobj(filtered)

    scipy_mode = {"periodic": "wrap", "reflect": "reflect", "constant": "constant"}[
        boundary
    ]
    sigma_pixels = sigma / images.sampling[0]
    expected = gaussian_filter(
        array.real, sigma=sigma_pixels, mode=scipy_mode
    ) + 1j * gaussian_filter(array.imag, sigma=sigma_pixels, mode=scipy_mode)
    np.testing.assert_allclose(filtered, expected, atol=1e-9)

    # The Lorentzian family shares the same convolution helper.
    for method, args, kwargs in [
        ("lorentzian_filter", (0.3,), {}),
        ("voigtian_filter", (0.3, 0.3), {}),
        ("pseudo_voigtian_filter", (0.3, 0.3), dict(eta=0.5)),
    ]:
        out = getattr(images, method)(*args, boundary=boundary, **kwargs).array
        assert np.iscomplexobj(out), method
        assert np.abs(out.imag).max() > 0, method


def test_dtype_preserving_operations_keep_complex():
    """Operations that pass their input values through must declare a dask
    dtype that follows the input, not the configured precision.

    The declared dtype is the invariant worth pinning: a lazy array declared
    real while its blocks are complex is already wrong, and whether it goes on
    to actually lose the imaginary part depends on the chunking and on which
    dask assembly path runs -- which is exactly what made this hide (it
    surfaced only for voigtian_filter with boundary="constant"). So assert on
    the graph's dtype rather than hoping a given shape happens to trigger the
    cast, and check the computed result against the eager one as well.

    Complex measurements are ordinary here: center_of_mass returns complex
    Images, differential(return_complex=True) produces them.
    """
    rng = np.random.default_rng(0)

    def pair(measurement_cls, array, chunks, **kwargs):
        return (
            measurement_cls(array, **kwargs),
            measurement_cls(da.from_array(array, chunks=chunks), **kwargs),
        )

    dp_kwargs = dict(
        sampling=0.1,
        ensemble_axes_metadata=[ScanAxis(sampling=0.2, _main=True)] * 2,
        metadata={"energy": 100e3},
    )

    im_e, im_l = pair(
        Images, rng.random((32, 32)) + 1j * rng.random((32, 32)), (16, 16), sampling=0.1
    )
    lp_e, lp_l = pair(
        RealSpaceLineProfiles, rng.random(64) + 1j * rng.random(64), 32, sampling=0.1
    )
    dp_e, dp_l = pair(
        DiffractionPatterns,
        rng.random((4, 4, 16, 16)) + 1j * rng.random((4, 4, 16, 16)),
        (2, 2, 16, 16),
        **dp_kwargs,
    )

    cases = {
        "interpolate_line": (lambda m: m.interpolate_line((0, 0), (2, 2)), im_e, im_l),
        "line_profile_interpolate": (lambda m: m.interpolate(gpts=128), lp_e, lp_l),
        "bandlimit": (lambda m: m.bandlimit(0, 10), dp_e, dp_l),
        "integrate_radial": (lambda m: m.integrate_radial(0, 10), dp_e, dp_l),
        "azimuthal_average": (lambda m: m.azimuthal_average(), dp_e, dp_l),
    }

    for name, (operation, eager_in, lazy_in) in cases.items():
        lazy_result = operation(lazy_in)
        assert np.iscomplexobj(
            np.empty(0, dtype=lazy_result.array.dtype)
        ), f"{name} declares a real dask dtype for complex input"

        # A silent downcast only warns, so make it fail loudly here.
        with warnings.catch_warnings():
            warnings.simplefilter("error", np.exceptions.ComplexWarning)
            computed = np.asarray(lazy_result.compute().array)

        assert np.iscomplexobj(computed), f"{name} dropped the complex dtype"
        np.testing.assert_allclose(
            computed, np.asarray(operation(eager_in).compute().array), err_msg=name
        )


def _integer_frequencies(n, fftshift):
    """Integer frequency indices of an `n`-point axis in storage order."""
    frequencies = np.rint(np.fft.fftfreq(n, 1 / n)).astype(int)
    return np.fft.fftshift(frequencies) if fftshift else frequencies


def _step_bin_masks(scaled_r_squared, scale, num_bins, radial_sampling=1, width=1):
    """The pixels of each step bin of `azimuthal_average`, in exact arithmetic.

    The radii are in units of the smallest angular sampling and the integer array
    `scaled_r_squared` is `scale * r**2`. Bin k holds the pixels with
    `k * radial_sampling - width / 2 <= r < k * radial_sampling + width / 2`,
    which for an integer `scaled_r_squared` is a comparison with the ceilings
    of `scale` times the squared edges."""
    step, full_width = Fraction(radial_sampling), Fraction(width)
    masks = []
    for k in range(num_bins):
        lower, upper = k * step - full_width / 2, k * step + full_width / 2
        mask = scaled_r_squared < math.ceil(scale * upper**2)
        if lower > 0:
            mask &= scaled_r_squared >= math.ceil(scale * lower**2)
        masks.append(mask)
    return masks


@pytest.mark.parametrize("fftshift", [True, False])
@pytest.mark.parametrize("gpts", [(48, 36), (37, 50)])
def test_azimuthal_average_step_bins_partition_the_pattern(gpts, fftshift):
    """With the default radial sampling and width, bin k holds the pixels with
    (k - 1/2) <= sqrt(i**2 + j**2) < (k + 1/2) in units of the angular sampling,
    which no pixel radius sits on, so the bins hold the same pixels at every
    pattern size. The bins are chosen on the host in double precision whatever
    the configured precision, which only sets the dtype of the data averaged
    (see ..._four_to_three_sampling_ratio_is_independent_of_precision)."""
    data = np.random.default_rng(0).random(gpts) + 1.0

    patterns = DiffractionPatterns(
        data,
        sampling=1 / 16.29,
        fftshift=fftshift,
        metadata={"energy": 200e3},
    )
    profiles = patterns.azimuthal_average()

    i = _integer_frequencies(gpts[0], fftshift)[:, None]
    j = _integer_frequencies(gpts[1], fftshift)[None, :]
    r_squared = i**2 + j**2
    n = -min(i.min(), j.min())

    # The oracle's own bins: each pixel inside the last bin edge is in exactly one.
    masks = _step_bin_masks(r_squared, 1, n)
    inside = r_squared < math.ceil((n - Fraction(1, 2)) ** 2)
    assert np.array_equal(np.sum(masks, axis=0), inside)

    expected = [data[mask].mean() for mask in masks]
    assert profiles.shape == (n,)
    np.testing.assert_allclose(profiles.array, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    "gpts, extent, radial_sampling", [((18, 18), 10.0, 1.0), ((64, 64), 20.0, 3.0)]
)
def test_lazy_azimuthal_average_declares_its_bins(gpts, extent, radial_sampling):
    rng = np.random.default_rng(0)
    patterns = DiffractionPatterns(
        rng.random((4,) + gpts),
        sampling=1 / extent,
        fftshift=True,
        metadata={"energy": 200e3},
        ensemble_axes_metadata=[OrdinalAxis(values=tuple(range(4)))],
    )
    eager = patterns.azimuthal_average(radial_sampling=radial_sampling)
    lazy = patterns.ensure_lazy(chunks=(2, -1, -1)).azimuthal_average(
        radial_sampling=radial_sampling
    )

    assert lazy.array.shape == eager.array.shape
    assert lazy.array.compute().shape == eager.array.shape
    assert np.array_equal(lazy.array[:, -1].compute(), eager.array[:, -1])


@pytest.mark.parametrize("weighting_function", ["step", "gaussian"])
def test_lazy_azimuthal_average_graph_does_not_hold_pattern_sized_arrays(
    weighting_function,
):
    # A 512 x 512 pattern; arrays of its size in the graph would be megabytes.
    patterns = DiffractionPatterns(
        da.zeros((2, 512, 512), chunks=(1, 512, 512)),
        sampling=1 / 20.0,
        fftshift=True,
        metadata={"energy": 200e3},
        ensemble_axes_metadata=[OrdinalAxis(values=(0, 1))],
    )
    profiles = patterns.azimuthal_average(weighting_function=weighting_function)

    graph = dict(profiles.array.__dask_graph__())
    assert len(pickle.dumps(graph)) < 200_000


_SINGLE_PASS_CASE_LIST = [
    (1.0, 1.0, False, (1 / 20.0, 1 / 20.0), None, False),
    (0.7, 2.5, False, (1 / 20.0, 1 / 20.0), None, False),
    (3.0, 1.0, False, (1 / 20.0, 1 / 20.0), None, False),
    (1.0, 1.0, True, (1 / 20.0, 1 / 20.0), None, False),
    # gaps between narrow bins, and bins beyond the corner of the pattern:
    # bins with no pixels at all, which average to 0
    (0.4, 0.2, False, (1 / 20.0, 1 / 20.0), None, True),
    (1.0, 1.0, False, (1 / 20.0, 1 / 20.0), 60.0, True),
    # unequal x and y sampling, with non-integer radii
    (1.0, 1.0, False, (1 / 20.0, 1 / 30.0), None, False),
    (0.7, 2.5, True, (1 / 24.0, 1 / 20.0), None, False),
    (0.4, 0.2, False, (1 / 20.0, 1 / 30.0), None, True),
    (0.7, 2.5, False, (1 / 20.0, 1 / 30.0), 60.0, True),
]
_SINGLE_PASS_CASES = pytest.mark.parametrize(
    "radial_sampling, width, complex_, sampling, max_angle, has_empty_bins",
    _SINGLE_PASS_CASE_LIST,
)


def _assert_single_pass_equals_the_bin_by_bin_average(
    case, lazy, device, dtype, rtol, monkeypatch
):
    # One gather and one summing pass over the pixels of every step bin, against
    # a mask per bin: the default bins, overlapping ones (a pixel in several
    # bins), empty ones, complex patterns and unequal x and y sampling.
    import abtem.measurements

    radial_sampling, width, complex_, sampling, max_angle, has_empty_bins = case
    rng = np.random.default_rng(2)
    data = rng.random((3, 33, 40))
    if complex_:
        data = data + 1j * rng.random((3, 33, 40))
    patterns = DiffractionPatterns(
        data.astype(dtype),
        sampling=sampling,
        fftshift=True,
        metadata={"energy": 200e3},
        ensemble_axes_metadata=[OrdinalAxis(values=(0, 1, 2))],
    ).copy_to_device(device)
    if lazy:
        patterns = patterns.ensure_lazy(chunks=(1, -1, -1))

    def average():
        result = patterns.azimuthal_average(
            max_angle=max_angle, radial_sampling=radial_sampling, width=width
        )
        return result.compute()

    monkeypatch.setattr(abtem.measurements, "AZIMUTHAL_STEP_SINGLE_PASS", False)
    expected = average()
    monkeypatch.setattr(abtem.measurements, "AZIMUTHAL_STEP_SINGLE_PASS", True)
    result = average()

    assert_array_matches_device(result.array, device)
    assert result.array.dtype == expected.array.dtype == dtype
    assert result.shape == expected.shape
    # an empty bin is 0 for every member, and is not the NaN of a mean of nothing
    empty_bins = (asnumpy(expected.array) == 0).all(axis=0)
    assert empty_bins.any() == has_empty_bins
    assert np.isfinite(asnumpy(result.array)).all()
    np.testing.assert_allclose(
        asnumpy(result.array), asnumpy(expected.array), rtol=rtol, atol=0
    )


# The single pass sums a bin in a different order than the mask per bin, which
# is all that separates them: in float32 the worst relative difference over the
# cases is 2.9e-7, so 1e-6 leaves a margin of about 3.4; a wrong bin is an O(1)
# difference. Averages of positive data are positive and an empty bin is exactly 0
# in both, so no absolute tolerance is needed. In float64 the worst difference is
# 4.4e-16; 1e-12 is a wide margin.
_FLOAT32_RTOL = 1e-6
_FLOAT64_RTOL = 1e-12


@devices
@_SINGLE_PASS_CASES
def test_single_pass_azimuthal_average_equals_the_bin_by_bin_average(
    radial_sampling,
    width,
    complex_,
    sampling,
    max_angle,
    has_empty_bins,
    device,
    monkeypatch,
):
    case = radial_sampling, width, complex_, sampling, max_angle, has_empty_bins
    dtype = np.complex64 if complex_ else np.float32
    _assert_single_pass_equals_the_bin_by_bin_average(
        case, False, device, dtype, _FLOAT32_RTOL, monkeypatch
    )


@devices
def test_lazy_single_pass_azimuthal_average_equals_the_bin_by_bin_average(
    device, monkeypatch
):
    # The lazy average reads the same runs from a delayed node, block by block;
    # the kernel is the same for every case, so the default bins and overlapping
    # bins of a complex pattern with unequal sampling show it.
    for index in (0, 7):
        case = _SINGLE_PASS_CASE_LIST[index]
        dtype = np.complex64 if case[2] else np.float32
        _assert_single_pass_equals_the_bin_by_bin_average(
            case, True, device, dtype, _FLOAT32_RTOL, monkeypatch
        )


@float64_devices
@_SINGLE_PASS_CASES
def test_single_pass_azimuthal_average_equals_the_bin_by_bin_average_in_float64(
    radial_sampling,
    width,
    complex_,
    sampling,
    max_angle,
    has_empty_bins,
    device,
    monkeypatch,
):
    # the double-precision summing kernel of CuPy
    case = radial_sampling, width, complex_, sampling, max_angle, has_empty_bins
    dtype = np.complex128 if complex_ else np.float64
    _assert_single_pass_equals_the_bin_by_bin_average(
        case, False, device, dtype, _FLOAT64_RTOL, monkeypatch
    )


@float64_devices
def test_lazy_single_pass_azimuthal_average_equals_the_bin_by_bin_average_in_float64(
    device, monkeypatch
):
    # overlapping bins of a complex pattern with unequal sampling, in blocks
    _assert_single_pass_equals_the_bin_by_bin_average(
        _SINGLE_PASS_CASE_LIST[7],
        True,
        device,
        np.complex128,
        _FLOAT64_RTOL,
        monkeypatch,
    )


def _azimuthal_average_oracle(
    data, sampling, radial_sampling, width, weighting_function
):
    """The azimuthal average of centred (fftshifted) patterns, bin by bin.

    The radius of a pixel is its integer frequency index times the sampling, in
    units of the smallest sampling; bin k is centred at k * radial_sampling and
    runs to the largest of the half-extents of the two axes. A step bin holds
    the pixels with `c - width / 2 <= r < c + width / 2`; a Gaussian bin weights
    them by `exp(-(r - c)**2 / (width**2 / 2))`. An average is the weighted sum
    over the weights."""
    scales = [s / min(sampling) for s in sampling]
    frequencies = [
        np.fft.fftshift(np.fft.fftfreq(n, 1 / n)) * scale
        for n, scale in zip(data.shape[-2:], scales)
    ]
    radii = np.hypot(frequencies[0][:, None], frequencies[1][None, :])
    max_radius = max(n // 2 * scale for n, scale in zip(data.shape[-2:], scales))
    # the ratio of the samplings is inexact: 24.000000000000004 is 24 bins' worth
    num_bins = math.ceil(round(max_radius / radial_sampling, 7))
    averages = np.zeros(data.shape[:-2] + (num_bins,))
    for k in range(averages.shape[-1]):
        center = k * radial_sampling
        if weighting_function == "step":
            weights = (
                (center - width / 2 <= radii) & (radii < center + width / 2)
            ).astype(float)
        else:
            weights = np.exp(-((radii - center) ** 2) / (width**2 / 2))
        if weights.sum() > 0:
            averages[..., k] = (data * weights).sum(axis=(-2, -1)) / weights.sum()
    return averages


@devices
@lazy_params
@pytest.mark.parametrize(
    "weighting_function, sampling, radial_sampling, width",
    [
        # no pixel is on the edge of a default step bin with equal sampling
        ("step", (1 / 20.0, 1 / 20.0), 1.0, 1.0),
        ("gaussian", (1 / 20.0, 1 / 20.0), 1.0, 1.0),
        # unequal x and y sampling: a swapped or dropped scale changes every radius
        ("gaussian", (1 / 20.0, 1 / 30.0), 0.7, 2.5),
        ("gaussian", (1 / 24.0, 1 / 20.0), 0.5, 1.5),
    ],
)
def test_azimuthal_average_on_a_device_equals_the_numpy_average(
    weighting_function, sampling, radial_sampling, width, lazy, device
):
    # the averages were collected in a host array, so on CuPy every eager or
    # lazy average failed assigning the device sums into it. The oracle is NumPy
    # on the host in float64; the float32 averages of positive data differ from
    # it by at most 1.6e-7 on the CPU, so 1e-5 leaves a margin of 60 for a device
    # that rounds differently, where a wrong radius or weight is O(1).
    data = np.random.default_rng(1).random((3, 33, 40)).astype(np.float32)
    patterns = DiffractionPatterns(
        data,
        sampling=sampling,
        fftshift=True,
        metadata={"energy": 200e3},
        ensemble_axes_metadata=[OrdinalAxis(values=(0, 1, 2))],
    ).copy_to_device(device)
    if lazy:
        patterns = patterns.ensure_lazy(chunks=(1, -1, -1))
    expected = _azimuthal_average_oracle(
        data.astype(np.float64), sampling, radial_sampling, width, weighting_function
    )

    result = patterns.azimuthal_average(
        radial_sampling=radial_sampling,
        width=width,
        weighting_function=weighting_function,
    ).compute()

    assert_array_matches_device(result.array, device)
    assert result.shape == expected.shape
    np.testing.assert_allclose(asnumpy(result.array), expected, rtol=1e-5)


@devices
@pytest.mark.parametrize("scheduler", ["synchronous", "threads"])
def test_lazy_azimuthal_average_on_a_device_matches_the_eager_average_per_scheduler(
    device, scheduler
):
    # six blocks read the bounds the delayed node made on the device; each must give
    # what the eager average on that device gives. Within rounding: a device sums a
    # block of one pattern in a different order than a batch of six.
    data = np.random.default_rng(2).random((6, 33, 40)).astype(np.float32)
    patterns = DiffractionPatterns(
        data,
        sampling=1 / 20.0,
        fftshift=True,
        metadata={"energy": 200e3},
        ensemble_axes_metadata=[OrdinalAxis(values=tuple(range(6)))],
    ).copy_to_device(device)
    eager = patterns.azimuthal_average(radial_sampling=0.7, width=1.3)

    lazy = patterns.ensure_lazy(chunks=(1, -1, -1))
    assert lazy.array.numblocks[0] == 6
    result = lazy.azimuthal_average(radial_sampling=0.7, width=1.3)
    result_array = result.array.compute(scheduler=scheduler)

    assert_array_matches_device(result_array, device)
    np.testing.assert_allclose(
        asnumpy(result_array), asnumpy(eager.array), rtol=1e-5, atol=1e-7
    )


@devices
def test_on_device_of_copies_only_what_is_not_on_the_device(device):
    like = copy_to_device(np.zeros((3, 4), dtype=np.float32), device)
    xp = get_array_module(like)

    on_device = xp.arange(6, dtype=np.int32)
    assert _on_device_of(on_device, like) is on_device

    host = np.arange(6, dtype=np.int32)
    copied = _on_device_of(host, like)
    assert_array_matches_device(copied, device)
    np.testing.assert_array_equal(asnumpy(copied), host)


@pytest.mark.gpu
@pytest.mark.multigpu
@pytest.mark.skipif(_gpu_count() < 2, reason="needs two GPUs")
def test_on_device_of_copies_from_another_gpu():
    # a bounds node computed on one GPU read by a block that lives on another
    with cp.cuda.Device(1):
        bounds = cp.arange(6, dtype=np.int32)
    with cp.cuda.Device(0):
        like = cp.zeros((3, 4), dtype=np.float32)

    copied = _on_device_of(bounds, like)

    assert copied.device == like.device
    np.testing.assert_array_equal(cp.asnumpy(copied), np.arange(6))


@devices
@pytest.mark.parametrize(
    "gpts, scales, radial_sampling, width",
    [
        ((33, 48), (1.0, 1.0), 1.0, 1.0),
        ((40, 40), (1.0, 1.0), 0.7, 2.5),
        # unequal x and y sampling: non-integer radii, where np.hypot and
        # sqrt(x**2 + y**2) can differ in the last bit of r
        ((33, 48), (1.0, 1.5), 1.0, 1.0),
        ((40, 36), (1.0, 1.25), 0.5, 2.0),
    ],
)
def test_azimuthal_step_bounds_are_the_bins_on_the_device(
    gpts, scales, radial_sampling, width, device
):
    # the bins of every pixel, written out with a meshgrid; the bounds are made
    # on the device of the patterns once, for every block to share
    coordinates = tuple(
        np.fft.fftshift(np.fft.fftfreq(n, 1 / n)) * scale
        for n, scale in zip(gpts, scales)
    )
    x, y = np.meshgrid(*coordinates, indexing="ij")
    r = np.sqrt(x**2 + y**2)
    expected_first = np.floor(np.round((r - width / 2) / radial_sampling + 1, 7))
    expected_last = np.floor(np.round((r + width / 2) / radial_sampling, 7))

    first, last = DiffractionPatterns._azimuthal_step_bounds(
        coordinates, radial_sampling, width, device=device
    )

    for bound, expected in ((first, expected_first), (last, expected_last)):
        assert_array_matches_device(bound, device)
        assert bound.dtype == np.int32
        np.testing.assert_array_equal(asnumpy(bound), expected.astype(np.int32))


@devices
@pytest.mark.parametrize("block_pixels", [1, 50, 333, 1 << 16])
@pytest.mark.parametrize(
    "gpts, scales, radial_sampling, width, num_bins",
    [
        ((33, 48), (1.0, 1.0), 1.0, 1.0, 24),
        # overlapping bins: a pixel is in several runs
        ((40, 36), (1.0, 1.25), 0.7, 2.5, 26),
        # gaps between bins, and bins beyond the corner of the pattern
        ((33, 48), (1.0, 1.5), 3.0, 1.0, 40),
        ((40, 40), (1.0, 1.0), 1.0, 0.0, 30),
        # a single row and a single pixel
        ((1, 7), (1.0, 1.0), 1.0, 1.0, 5),
        ((1, 1), (1.0, 1.0), 1.0, 1.0, 1),
    ],
)
def test_azimuthal_step_runs_hold_the_pixels_of_every_bin_in_pattern_order(
    gpts, scales, radial_sampling, width, num_bins, block_pixels, device, monkeypatch
):
    # The runs are sorted a block of rows at a time: the pixels of each bin, in
    # the order of the pattern, whatever the size of the blocks.
    row_blocks = DiffractionPatterns._azimuthal_step_row_blocks
    monkeypatch.setattr(
        DiffractionPatterns,
        "_azimuthal_step_row_blocks",
        staticmethod(
            lambda coordinates, radial_sampling, width, radii=None: row_blocks(
                coordinates,
                radial_sampling,
                width,
                block_pixels=block_pixels,
                radii=radii,
            )
        ),
    )
    coordinates = tuple(
        np.fft.fftshift(np.fft.fftfreq(n, 1 / n)) * scale
        for n, scale in zip(gpts, scales)
    )
    first, last = DiffractionPatterns._azimuthal_step_bounds(
        coordinates, radial_sampling, width
    )

    pixels, separators, counts = DiffractionPatterns._azimuthal_step_runs(
        coordinates, radial_sampling, width, num_bins, device=device
    )

    for run in (pixels, separators, counts):
        assert_array_matches_device(run, device)
    pixels, separators, counts = (asnumpy(run) for run in (pixels, separators, counts))
    expected = [np.flatnonzero((first <= k) & (k <= last)) for k in range(num_bins)]
    assert pixels.dtype == np.int32
    np.testing.assert_array_equal(counts, [len(run) for run in expected])
    np.testing.assert_array_equal(separators, np.concatenate(([0], np.cumsum(counts))))
    assert len(pixels) == separators[-1]
    for k, run in enumerate(expected):
        np.testing.assert_array_equal(pixels[separators[k] : separators[k + 1]], run)


@pytest.mark.parametrize("single_pass", [True, False])
@pytest.mark.parametrize("num_blocks", [2, 8])
def test_lazy_azimuthal_average_shares_one_step_node_between_all_blocks(
    single_pass, num_blocks, monkeypatch
):
    # The bins of the pixels are made once, by one delayed node that every block
    # reads, not once per block (or at the call, with the bins embedded in the
    # graph). In the graph that is exactly one task, besides the blocks'
    # inputs, that all the blocks depend on.
    import abtem.measurements

    monkeypatch.setattr(abtem.measurements, "AZIMUTHAL_STEP_SINGLE_PASS", single_pass)
    data = np.random.default_rng(0).random((8, 32, 32))
    patterns = DiffractionPatterns(
        data,
        sampling=1 / 20.0,
        metadata={"energy": 200e3},
        ensemble_axes_metadata=[OrdinalAxis(values=tuple(range(8)))],
    )
    eager = patterns.azimuthal_average()

    lazy = patterns.ensure_lazy(chunks=(8 // num_blocks, -1, -1)).azimuthal_average()

    assert lazy.array.numblocks[0] == num_blocks
    _, dependents = get_deps(dict(lazy.array.__dask_graph__()))
    shared = [key for key, users in dependents.items() if len(users) == num_blocks]
    assert len(shared) == 1
    np.testing.assert_array_equal(
        lazy.array.compute(scheduler="synchronous"), eager.array
    )


@pytest.mark.parametrize("lazy", [False, True])
def test_azimuthal_average_rejects_an_unknown_weighting_function_at_the_call(lazy):
    patterns = DiffractionPatterns(
        np.ones((16, 16)), sampling=1 / 10.0, metadata={"energy": 200e3}
    )
    if lazy:
        patterns = patterns.ensure_lazy()
    with pytest.raises(ValueError, match="weighting function must be"):
        patterns.azimuthal_average(weighting_function="bad")


def test_azimuthal_average_with_a_four_to_three_sampling_ratio_is_independent_of_precision():
    data = np.random.default_rng(0).random((128, 96)) + 1.0
    profiles = {}
    for precision in ("float32", "float64"):
        with abtem.config.set({"precision": precision}):
            patterns = DiffractionPatterns(
                data.astype(precision),
                sampling=(1 / 30.0, 1 / 22.5),
                metadata={"energy": 200e3},
            )
            profiles[precision] = patterns.azimuthal_average().array

    assert profiles["float32"].shape == profiles["float64"].shape
    np.testing.assert_allclose(
        profiles["float32"].astype(np.float64), profiles["float64"], rtol=1e-6, atol=0
    )


@pytest.mark.parametrize("fftshift", [True, False])
def test_azimuthal_average_with_a_three_to_two_sampling_ratio_follows_the_bin_rule(
    fftshift,
):
    """With sampling (1 / (3 a), 1 / (2 a)) the pixels at frequency (0, +-1) have
    the radius 3 / 2 in units of the finer sampling, exactly on the edge between
    bins 1 and 2, but the ratio of the angular samplings is not exactly 3 / 2 in
    floating point. They belong to bin 2."""
    a = 5.431
    gpts = (48, 32)
    data = np.random.default_rng(0).random(gpts) + 1.0

    patterns = DiffractionPatterns(
        data,
        sampling=(1 / (3 * a), 1 / (2 * a)),
        fftshift=fftshift,
        metadata={"energy": 200e3},
    )
    profiles = patterns.azimuthal_average()

    i = _integer_frequencies(gpts[0], fftshift)[:, None]
    j = _integer_frequencies(gpts[1], fftshift)[None, :]
    # (2 r)**2 in units of the finer sampling is the integer 4 i**2 + 9 j**2.
    n = 24
    assert -i.min() == n and 3 * -j.min() == 2 * n
    masks = _step_bin_masks(4 * i**2 + 9 * j**2, 4, n)

    expected = [data[mask].mean() for mask in masks]
    assert profiles.shape == (n,)
    np.testing.assert_allclose(profiles.array, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    "gpts, radial_sampling, width",
    [((30, 30), "0.2", "0.4"), ((25, 24), "0.1", "0.2")],
)
def test_azimuthal_average_with_decimal_steps_follows_the_bin_rule(
    gpts, radial_sampling, width
):
    """Bin edges at decimal multiples of the sampling, such as 2.0 = 20 * 0.1,
    are exact: 1.9 / 0.1 is 18.999999999999996 in floating point."""
    data = np.random.default_rng(0).random(gpts) + 1.0

    patterns = DiffractionPatterns(
        data, sampling=1 / 16.29, fftshift=True, metadata={"energy": 200e3}
    )
    profiles = patterns.azimuthal_average(
        radial_sampling=float(radial_sampling), width=float(width)
    )

    i = _integer_frequencies(gpts[0], True)[:, None]
    j = _integer_frequencies(gpts[1], True)[None, :]
    n = math.ceil(-min(i.min(), j.min()) / Fraction(radial_sampling))
    masks = _step_bin_masks(
        i**2 + j**2,
        1,
        n,
        radial_sampling=Fraction(radial_sampling),
        width=Fraction(width),
    )
    expected = [
        data[mask].astype(np.float64).mean() if mask.any() else 0.0 for mask in masks
    ]

    assert profiles.shape == (n,)
    np.testing.assert_allclose(profiles.array, expected, rtol=1e-12, atol=0)


@pytest.mark.slow
def test_azimuthal_average_in_float32_keeps_pixels_of_a_large_pattern_in_their_bin():
    """The pixel at frequency (2116, 46) has the radius 2116.49994, in the bin
    centered at 2116 and half a unit from the next edge, which float32 radii of
    that size cannot resolve. Slow (a 4240 x 96 pattern in 2118 bins): it guards
    against a return to radii in the configured precision."""
    data = np.zeros((4240, 96), dtype=np.float32)
    data[2120 + 2116, 48 + 46] = 1.0
    with abtem.config.set({"precision": "float32"}):
        patterns = DiffractionPatterns(
            data, sampling=1 / 50.0, fftshift=True, metadata={"energy": 200e3}
        )
        profiles = patterns.azimuthal_average(
            max_angle=2118 * patterns.angular_sampling[0]
        )

    assert profiles.shape == (2118,)
    assert np.flatnonzero(profiles.array).tolist() == [2116]


@requires_gpu
@pytest.mark.parametrize("boundary", ["periodic", "reflect", "constant"])
@lazy_params
@pytest.mark.parametrize("complex_input", [False, True])
def test_gaussian_family_filters_match_cpu_and_gpu(boundary, lazy, complex_input):
    """gaussian_filter (and, through it, voigtian_filter/pseudo_voigtian_filter) uses
    a different implementation on GPU than on CPU -- FFT-based convolution instead of
    cupyx.scipy.ndimage.gaussian_filter -- to avoid per-(sigma, shape) CUDA kernel
    recompilation overhead. Nothing else in the suite checks the two backends agree
    numerically, so do that explicitly here for all three boundary modes.

    Complex measurements take a different branch again (the real-input FFTs reject
    them), and they are an ordinary case: DiffractionPatterns.center_of_mass returns
    complex Images, so smoothing one is a normal DPC/CoM step. A complex wave function
    stands in for that here -- it exercises the same dtype without needing a scan.
    """
    wave = Probe(energy=100e3, semiangle_cutoff=30, extent=10, gpts=48)
    built = wave.build((0, 0), lazy=lazy)

    if complex_input:
        images_cpu = Images(built.array, sampling=built.sampling)
    else:
        images_cpu = built.intensity()

    assert np.iscomplexobj(images_cpu.array) == complex_input
    images_gpu = images_cpu.to_gpu()

    sigma, gamma = 0.7, 0.4
    for method, kwargs in [
        ("gaussian_filter", dict(sigma=sigma)),
        ("voigtian_filter", dict(gaussian_sigma=sigma, lorentzian_gamma=gamma)),
        (
            "pseudo_voigtian_filter",
            dict(gaussian_sigma=sigma, lorentzian_gamma=gamma, eta=0.5),
        ),
    ]:
        cpu_array = getattr(images_cpu, method)(boundary=boundary, **kwargs)
        gpu_array = getattr(images_gpu, method)(boundary=boundary, **kwargs)
        cpu_array = cpu_array.compute().array
        gpu_array = gpu_array.to_cpu().compute().array

        assert np.iscomplexobj(gpu_array) == complex_input, method

        # Scale the absolute tolerance to the data: a probe's values are of
        # order 1e-5 here, so a fixed atol would pass no matter what the two
        # backends returned. The two paths (scipy.ndimage vs the FFT helper)
        # differ by ~2e-7 of the peak when measured on the same input, so
        # this leaves a comfortable margin for cuFFT rounding.
        np.testing.assert_allclose(
            cpu_array,
            gpu_array,
            atol=1e-5 * np.abs(cpu_array).max(),
            rtol=1e-5,
            err_msg=f"{method} disagrees between CPU and GPU",
        )


@requires_gpu
@lazy_params
def test_gaussian_source_size_matches_cpu_and_gpu(lazy):
    """gaussian_source_size hits the same GPU-only FFT code path as
    Images.gaussian_filter, but convolves along the (non-trailing) scan axes
    instead of the trailing two -- check CPU/GPU agreement there too.
    """
    rng = np.random.default_rng(0)
    array = rng.random((6, 5, 12, 12))
    if lazy:
        array = da.from_array(array, chunks=(2, 2, 12, 12))

    ensemble_axes_metadata = [
        ScanAxis(sampling=0.5, _main=True),
        ScanAxis(sampling=0.5, _main=True),
    ]
    measurement_cpu = DiffractionPatterns(
        array,
        sampling=0.1,
        ensemble_axes_metadata=ensemble_axes_metadata,
        metadata={"energy": 100e3},
    )
    measurement_gpu = measurement_cpu.to_gpu()

    cpu = measurement_cpu.gaussian_source_size(0.6)
    gpu_result = measurement_gpu.gaussian_source_size(0.6)
    np.testing.assert_allclose(
        cpu.compute().array,
        gpu_result.to_cpu().compute().array,
        atol=1e-5,
        rtol=1e-5,
    )


def test_gaussian_source_size_lazy_matches_eager_at_edges():
    """The lazy path must wrap periodically at the scan-grid edges, like the
    eager path (regression test for abTEM discussion 483)."""
    rng = np.random.default_rng(0)
    array = rng.random((12, 12, 4, 4))
    ensemble_axes_metadata = [
        ScanAxis(sampling=0.5, _main=True),
        ScanAxis(sampling=0.5, _main=True),
    ]

    def make(a):
        return DiffractionPatterns(
            a,
            sampling=0.1,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata={"energy": 100e3},
        )

    eager = make(array).gaussian_source_size(0.6).array
    lazy = (
        make(da.from_array(array, chunks=(6, 6, 4, 4)))
        .gaussian_source_size(0.6)
        .compute()
        .array
    )
    np.testing.assert_allclose(lazy, eager, atol=1e-10)


# @given(data=st.data())
# @pytest.mark.parametrize('lazy', [True, False])
# @pytest.mark.parametrize('device', ['cpu', gpu])
# def test_diffractograms(data, lazy, device):
#     measurement = data.draw(abtem_st.images(lazy=lazy, device=device))
#     measurement.diffractograms()


def _periodic_gaussian_blob(gpts, sampling, center, sigma):
    """exp(-|r - center|² / (2 sigma²)) on a periodic grid (minimum-image
    distance), peak 1."""
    extent = [n * d for n, d in zip(gpts, sampling)]
    coords = []
    for n, d, c, L in zip(gpts, sampling, center, extent):
        r = np.arange(n) * d - c
        coords.append(r - L * np.round(r / L))
    x, y = np.meshgrid(*coords, indexing="ij")
    return np.exp(-(x**2 + y**2) / (2 * sigma**2))


def _make_images(array, sampling, lazy, device):
    array = array.astype(get_dtype(complex=False))
    if lazy:
        array = da.from_array(array, chunks=(array.shape[0] // 2, -1))
    return Images(array, sampling=sampling).copy_to_device(device)


def _line_values(line):
    return np.asarray(asnumpy(line.compute().array), dtype=np.float64)


@lazy_params
@devices
def test_images_interpolate_line_through_grid_nodes(lazy, device):
    """A line running along a grid row/column, sampled at the grid spacing,
    samples only grid nodes, where spline interpolation is exact -- so the
    profile equals that row/column of the image. The image is anisotropic in
    shape and sampling so that an x/y mix-up changes the result."""
    rng = np.random.default_rng(7)
    gpts, sampling = (48, 64), (0.2, 0.15)
    array = rng.random(gpts)
    images = _make_images(array, sampling, lazy, device)
    extent = images.extent

    # Along y at x = 0 (the first row of the array).
    line = images.interpolate_line(start=(0, 0), end=(0, extent[1]), gpts=gpts[1])
    _assert_matches_reference(_line_values(line), array[0])

    # Along x at y = y_j (the j-th column).
    j = 17
    line = images.interpolate_line(
        start=(0, j * sampling[1]), end=(extent[0], j * sampling[1]), gpts=gpts[0]
    )
    _assert_matches_reference(_line_values(line), array[:, j])


@lazy_params
@devices
def test_images_interpolate_line_of_a_width_within_half_a_pixel_is_on_the_line(
    lazy, device
):
    """A width of at most half the smallest pixel has one perpendicular sample,
    which is on the line: through grid nodes it equals the line of no width."""
    rng = np.random.default_rng(11)
    gpts, sampling = (24, 32), (0.2, 0.15)
    array = rng.random(gpts)
    images = _make_images(array, sampling, lazy, device)
    extent = images.extent

    for width in (0.0, 0.05, 0.07):  # one sample, below min(sampling) / 2 = 0.075
        line = images.interpolate_line(
            start=(7 * sampling[0], 0),
            end=(7 * sampling[0], extent[1]),
            gpts=gpts[1],
            width=width,
            order=1,
        )
        _assert_matches_reference(_line_values(line), array[7])


@pytest.mark.parametrize("perpendicular_axis", [0, 1])
@lazy_params
@devices
def test_images_interpolate_line_width_averages_over_exactly_the_width(
    perpendicular_axis, lazy, device
):
    """A stripe that is 1 on the nodes within K pixels of its centre line and 0
    beyond, with the line along the stripe and a width of 2 K pixels of the
    perpendicular axis, averages to exactly 1: every sample lies within the
    width, where the (linear) interpolation of the stripe is 1. Samples that
    reach beyond the width enter the stripe's edge ramp, between K and K + 1
    pixels, and average below 1. The image is anisotropic and has gpts
    (60, 90), so that a swapped axis or a pixel size applied to the wrong axis
    moves the samples."""
    gpts, sampling = (60, 90), (0.05, 0.08)
    half_pixels, axis = 5, perpendicular_axis
    centre = gpts[axis] // 2
    stripe = (np.abs(np.arange(gpts[axis]) - centre) <= half_pixels).astype(float)
    array = (
        np.broadcast_to(stripe[:, None], gpts)
        if axis == 0
        else np.broadcast_to(stripe[None], gpts)
    )
    images = _make_images(np.array(array), sampling, lazy, device)
    width = 2 * half_pixels * sampling[axis]

    c = centre * sampling[axis]
    if axis == 0:
        start, end = (c, 10 * sampling[1]), (c, 80 * sampling[1])
    else:
        start, end = (10 * sampling[0], c), (50 * sampling[0], c)
    line = images.interpolate_line(start=start, end=end, gpts=20, width=width, order=1)
    np.testing.assert_allclose(_line_values(line), 1.0, rtol=0, atol=1e-5)


def test_interpolate_line_rejects_a_negative_width():
    images = Images(np.ones((20, 30)), sampling=(0.1, 0.1))
    with pytest.raises(ValueError, match=r"width must be >= 0, got -0\.3"):
        images.interpolate_line(start=(0.5, 0.5), end=(1.5, 0.5), gpts=5, width=-0.3)
    with pytest.raises(ValueError, match=r"width must be >= 0, got -0\.3"):
        images.interpolate_line_at_position(
            center=(1.0, 1.0), angle=0.0, extent=1.0, gpts=5, width=-0.3
        )


@lazy_params
@devices
def test_images_default_interpolate_line_spans_the_y_extent(lazy, device):
    """The default line runs from (0, 0) along y. On a non-square image
    (extent 1.6 x 4.0 Å) it must span the y extent, so at the default sampling
    (the grid spacing) it samples exactly the first row of the array, 40
    points. Taking its length from the x extent gave 16 points."""
    rng = np.random.default_rng(3)
    array = rng.random((16, 40))
    images = _make_images(array, 0.1, lazy, device)

    for fractional in (False, True):
        line = images.interpolate_line(fractional=fractional)
        assert line.shape == (40,), fractional
        _assert_matches_reference(_line_values(line), array[0])


@settings(max_examples=10, deadline=None)
@given(data=st.data())
@lazy_params
@devices
def test_images_interpolate_line_at_position(data, lazy, device):
    """A line of length L at any angle through the centre c of a rotationally
    symmetric Gaussian blob exp(-|r - c|²/2σ²) samples exp(-t²/2σ²),
    t = -L/2 ... L/2, independent of the angle (analytic profile)."""
    # Anisotropic sampling, so pixel/physical-unit mix-ups show; the line
    # may extend past the image edge, where the image is periodic.
    gpts, sampling, sigma, length, n = (128, 160), (0.1, 0.08), 0.8, 6.0, 121
    center = data.draw(
        st.tuples(
            *(
                st.floats(min_value=0, max_value=g * d, exclude_max=True)
                for g, d in zip(gpts, sampling)
            )
        ),
        label="center",
    )
    angle = data.draw(st.floats(min_value=0, max_value=360.0), label="angle")

    images = _make_images(
        _periodic_gaussian_blob(gpts, sampling, center, sigma), sampling, lazy, device
    )
    line = images.interpolate_line_at_position(
        center=center, angle=angle, extent=length, gpts=n, endpoint=True
    )

    t = np.linspace(-length / 2, length / 2, n)
    expected = np.exp(-(t**2) / (2 * sigma**2))
    # Cubic-spline interpolation of a Gaussian 8-10 pixels wide errs by
    # ~1e-4 of the peak; 1e-3 still rejects any off-centre or mis-rotated
    # line (a 0.1 Å offset changes the profile by ~1e-2 of the peak).
    _assert_matches_reference(_line_values(line), expected, rel=1e-3)

    # Averaging across a perpendicular width preserves the rotational
    # symmetry: the profile must not depend on the angle.
    width = data.draw(st.floats(min_value=0.1, max_value=2.0), label="width")
    other_angle = data.draw(st.floats(min_value=0, max_value=360.0), label="angle2")
    wide = [
        _line_values(
            images.interpolate_line_at_position(
                center=center, angle=a, extent=length, gpts=n, width=width
            )
        )
        for a in (angle, other_angle)
    ]
    _assert_matches_reference(wide[0], wide[1], rel=1e-3)


@devices
@pytest.mark.parametrize("order", [1, 3])
def test_interpolate_stack_just_below_grid_nodes(device, order):
    """Coordinates a hair below a grid node must give that node's value. With
    float64 coordinates on a float32 image, cupyx's spline kernel took the
    index from the float32-rounded coordinate and the weights from the
    float64 one, and returned the value at the next node instead."""
    rng = np.random.default_rng(11)
    array = rng.random((16, 24)).astype(np.float32)
    k = np.arange(1, 15)
    positions = np.stack([k - 1e-12, np.full(k.shape, 5.0)], axis=-1)
    if device == "gpu":
        cp = pytest.importorskip("cupy")
        values = _interpolate_stack(
            cp.asarray(array), cp.asarray(positions), mode="wrap", order=order
        )
    else:
        values = _interpolate_stack(array, positions, mode="wrap", order=order)
    np.testing.assert_allclose(asnumpy(values), array[k, 5], rtol=0, atol=1e-5)


_EPS32 = np.finfo(np.float32).eps


def _spline_interpolate(array, entry):
    """Spline-interpolate a 2D array (possibly on the GPU) by one of the three
    public entry points that reach map_coordinates: to 1.31 times the points
    for the images, to twice the number of rows along the diagonal for the
    line, and to 1.31 times the points of the first two rows, joined into one
    profile, for the profile."""
    if entry == "profile":
        profiles = RealSpaceLineProfiles(array[:2].reshape(-1), sampling=0.1)
        return profiles.interpolate(gpts=int(profiles.shape[-1] * 1.31)).array
    images = Images(array, sampling=(0.1, 0.1))
    if entry == "line":
        return images.interpolate_line(
            start=(0.0, 0.0), end=images.extent, gpts=2 * array.shape[0]
        ).array
    gpts = (int(array.shape[0] * 1.31), int(array.shape[1] * 1.31))
    return images.interpolate(gpts=gpts, method="spline").array


@pytest.mark.parametrize("entry", ["images", "line", "profile"])
def test_cupy_branch_hands_map_coordinates_double_precision(entry, monkeypatch):
    """The CuPy branch gives map_coordinates a double-precision input and
    coordinates. cupyx's kernel computes in the precision of its input, so a
    single-precision one takes the starting index from the float32-rounded
    coordinate and the weights from the float64 one, and float32 coordinates
    are rounded by up to half a float32 spacing. Pinned to the CPU: the test
    is about what reaches cupyx, which does not depend on the device, with
    SciPy's map_coordinates in place of cupyx's."""
    # 384 x 256: the sizes differ, so a swapped axis changes the coordinates.
    array = np.random.default_rng(3).random((384, 256)).astype(np.float32)
    expected = _spline_interpolate(array, entry)

    seen = []

    def spy(input, coordinates, **kwargs):
        seen.append((input.dtype, coordinates.dtype))
        return scipy.ndimage.map_coordinates(input, coordinates, **kwargs)

    monkeypatch.setattr(abtem.measurements, "cp", np)
    monkeypatch.setattr(
        abtem.measurements,
        "get_ndimage_module",
        lambda array: types.SimpleNamespace(map_coordinates=spy),
    )
    result = _spline_interpolate(array, entry)

    assert seen
    assert set(seen) == {(np.dtype(np.float64),) * 2}
    assert result.dtype == np.float32
    np.testing.assert_allclose(
        result, expected, rtol=0, atol=8 * _EPS32 * np.abs(expected).max()
    )


@requires_gpu
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("entry", ["images", "line", "profile"])
def test_cupy_spline_interpolation_of_single_precision_data_matches_numpy(entry, dtype):
    """On the GPU, single-precision data interpolate to within a few float32
    roundings of the NumPy result, which SciPy computes in float64. The
    coordinates reach about 1000 pixels, where rounding them to float32 costs
    about 6e-5 of the maximum."""
    rng = np.random.default_rng(5)
    array = rng.random((1024, 768))
    if dtype == np.complex64:
        array = array + 1j * rng.random(array.shape)
    array = array.astype(dtype)

    expected = _spline_interpolate(array, entry)
    result = asnumpy(_spline_interpolate(copy_to_device(array, "gpu"), entry))

    assert result.dtype == dtype
    np.testing.assert_allclose(
        result, expected, rtol=0, atol=8 * _EPS32 * np.abs(expected).max()
    )


@requires_gpu
@pytest.mark.parametrize("order", [1, 3])
@pytest.mark.parametrize("delta", [1e-12, 2e-5])
def test_cupy_interpolation_just_below_far_grid_nodes(delta, order):
    """Far from the origin, where half a float32 spacing (3e-5 pixels near 1000)
    exceeds delta, a coordinate k - delta rounds to k in float32. The result
    must still be the NumPy one: neither the value at node k + 1, nor a value
    shifted by the rounded coordinate. The y positions are multiples of 1/64,
    exact in float32, so that only the x coordinate carries the offset. For
    order 1 and delta = 1e-12 the unrounded index gives the right value to
    within 1e-12 too, so only delta = 2e-5 tells the old result apart."""
    array = np.random.default_rng(7).random((1024, 768)).astype(np.float32)
    k = np.arange(900, 1000)
    y = np.round(np.linspace(700.0, 760.0, len(k)) * 64) / 64
    positions = np.stack([k - delta, y], axis=-1)

    expected = _interpolate_stack(array, positions, mode="wrap", order=order)
    result = _interpolate_stack(
        copy_to_device(array, "gpu"),
        copy_to_device(positions, "gpu"),
        mode="wrap",
        order=order,
    )

    np.testing.assert_allclose(
        asnumpy(result), expected, rtol=0, atol=8 * _EPS32 * np.abs(expected).max()
    )


def _line_pixel_positions(start, end, gpts, sampling, margin=0.0):
    """The pixel coordinates of gpts points along a line from start to end [Å],
    built in float64. A margin extends the line at both ends and, as a scan keeps
    its sampling, adds the points that fill it."""
    start, end = np.array(start), np.array(end)
    length = np.linalg.norm(end - start)
    direction = (end - start) / length
    start, end = start - margin * direction, end + margin * direction
    gpts = int(np.ceil((length + 2 * margin) / (length / gpts)))
    line = np.stack(
        [np.linspace(a, b, gpts, endpoint=False) for a, b in zip(start, end)], axis=-1
    )
    return line / np.array(sampling)


@pytest.mark.parametrize(
    "width, margin", [(0.0, 0.0), (0.3, 0.0), (0.0, 0.5), (0.3, 0.5)]
)
def test_interpolate_line_positions_are_float64(width, margin, monkeypatch):
    """interpolate_line hands map_coordinates positions that are exact in float64,
    not rounded to the float32 of a scan's positions, which is up to
    ulp32(position) / 2 / sampling pixels (3.8e-5 pixels near 100 Å at 0.1 Å).
    SciPy's map_coordinates records the coordinates. Pinned to NumPy: the
    positions of NumPy and CuPy are the same, and Metal stores them in float32."""
    sampling = (0.1, 0.07)
    # 384 x 256: the sizes differ, so a swapped axis changes the coordinates.
    array = np.random.default_rng(3).random((384, 256)).astype(np.float32)
    start, end, gpts = (1.3, 2.1), (30.7, 14.9), 503

    seen = []

    def spy(input, coordinates, **kwargs):
        seen.append(coordinates)
        return scipy.ndimage.map_coordinates(input, coordinates, **kwargs)

    monkeypatch.setattr(
        abtem.measurements,
        "get_ndimage_module",
        lambda array: types.SimpleNamespace(map_coordinates=spy),
    )
    Images(array, sampling=sampling).interpolate_line(
        start=start, end=end, gpts=gpts, width=width, margin=margin
    )

    (coordinates,) = seen
    assert coordinates.dtype == np.float64
    expected = _line_pixel_positions(start, end, gpts, sampling, margin)
    # The padding of 2 * order pixels shifts the coordinates. The samples across
    # the width are placed symmetrically about the line, so they average to it.
    mean = coordinates.T.reshape(len(expected), -1, 2).mean(axis=1) - 6
    np.testing.assert_allclose(mean, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("gpu", marks=requires_gpu.marks)]
)
def test_interpolate_line_matches_float64_reference(device):
    """Along a line reaching about 1000 pixels along the first axis and 750
    along the second, the interpolated values of single-precision data match
    SciPy's cubic spline at positions built in float64, to a few float32
    roundings. Positions rounded to float32 are off by up to 3.8e-5 pixels,
    which moves random data by 3.8e-5 of the maximum. NumPy and CuPy only: the
    Metal layer stores the positions in float32."""
    start, end = (1.7, 1.1), (100.9, 52.3)
    sampling = (0.1, 0.07)
    gpts = 2048
    array = np.random.default_rng(5).random((1024, 768)).astype(np.float32)
    positions = _line_pixel_positions(start, end, gpts, sampling)
    padded = np.pad(array.astype(np.float64), 6, mode="wrap")
    expected = scipy.ndimage.map_coordinates(padded, (positions + 6).T, order=3)

    images = Images(copy_to_device(array, device), sampling=sampling)
    result = asnumpy(images.interpolate_line(start, end, gpts=gpts, order=3).array)

    assert result.dtype == np.float32
    np.testing.assert_allclose(
        result, expected, rtol=0, atol=8 * _EPS32 * np.abs(expected).max()
    )


def test_interpolate_line_lazy_matches_eager_with_ensemble_axis():
    """Regression: interpolate_line's lazy path computed drop_axis/new_axis
    as if the base (spatial) axes were the *first* axes of the array
    (range(len(base_shape))), rather than the actual trailing axes after any
    ensemble axis. This never raised -- it silently produced wrong output
    (extra, duplicated blocks) once an ensemble axis had more than one dask
    chunk, and silently wrong values once *both* base axes had more than one
    chunk each (reproduced via a DiffractionPatterns array whose spatial
    axes were split by a large zarr save/reload -- an all-zero
    momentum-resolved spectrum from the lazy load vs. a correct one from the
    eagerly-computed data)."""
    import dask.array as da

    from abtem.core.axes import EnergyLossAxis, ReciprocalSpaceAxis
    from abtem.measurements import DiffractionPatterns

    n_energy, gpts = 6, 64
    rng = np.random.default_rng(0)
    array = rng.random((n_energy, gpts, gpts))
    energies = tuple(float(e) for e in np.linspace(0.01, 0.1, n_energy))

    def make_dp(chunks):
        lazy = da.from_array(array, chunks=chunks)
        return DiffractionPatterns.from_array_and_metadata(
            lazy,
            axes_metadata=[
                EnergyLossAxis(values=energies),
                ReciprocalSpaceAxis(sampling=0.02, label="x", units="1/A"),
                ReciprocalSpaceAxis(sampling=0.02, label="y", units="1/A"),
            ],
            metadata={"energy": 100e3},
        )

    truth = make_dp((n_energy, gpts, gpts)).interpolate_line(
        start=(0.0, 0.0), end=(0.0, gpts * 0.02), gpts=20, width=0.3, order=1,
        endpoint=True,
    ).compute().array

    for name, chunks in [
        ("multi_chunk_ensemble_axis", (1, gpts, gpts)),
        ("both_base_axes_chunked", (n_energy, gpts // 2, gpts // 2)),
    ]:
        dp = make_dp(chunks)
        line = dp.interpolate_line(
            start=(0.0, 0.0), end=(0.0, gpts * 0.02), gpts=20, width=0.3, order=1,
            endpoint=True,
        ).compute()
        assert line.array.shape == truth.shape, name
        np.testing.assert_allclose(line.array, truth, err_msg=name)


def test_line_profiles_add_to_plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    wave = Probe(energy=100e3, semiangle_cutoff=30, extent=20, gpts=64)
    image = wave.build((0, 0), lazy=False).intensity()
    line = image.interpolate_line(start=(1.0, 2.0), end=(15.0, 8.0), gpts=32)

    fig, ax = plt.subplots()
    try:
        (artist,) = line.add_to_plot(ax, color="r")
        assert isinstance(artist, Line2D)
        np.testing.assert_allclose(artist.get_xdata(), [1.0, 15.0])
        np.testing.assert_allclose(artist.get_ydata(), [2.0, 8.0])
    finally:
        plt.close(fig)


def test_line_profiles_add_to_plot_width_draws_the_averaging_width():
    """A profile averaged over a width is drawn as a rectangle of that width. The
    drawn rectangle must always reflect the profile's real averaging width, even
    if a caller passes a different width= to add_to_plot -- otherwise the plot
    would misrepresent the region the data was actually averaged over."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    wave = Probe(energy=100e3, semiangle_cutoff=30, extent=20, gpts=64)
    image = wave.build((0, 0), lazy=False).intensity()
    line = image.interpolate_line(start=(0.0, 0.0), end=(10.0, 0.0), width=2.0)

    fig, ax = plt.subplots()
    try:
        for kwargs in ({}, {"width": 5.0}):
            artist = line.add_to_plot(ax, **kwargs)
            assert isinstance(artist, Rectangle), kwargs
            assert artist.get_height() == 2.0, kwargs
    finally:
        plt.close(fig)


def test_line_profiles_add_to_plot_on_visualization():
    wave = Probe(energy=100e3, semiangle_cutoff=30, extent=20, gpts=64)
    image = wave.build((0, 0), lazy=False).intensity()
    line = image.interpolate_line(start=(1.0, 2.0), end=(15.0, 8.0), gpts=32)

    visualization = image.show(display=False)
    try:
        line.add_to_plot(visualization, color="r")
        for ax in np.array(visualization.axes).ravel():
            (artist,) = ax.get_lines()
            np.testing.assert_allclose(artist.get_xdata(), [1.0, 15.0])
            np.testing.assert_allclose(artist.get_ydata(), [2.0, 8.0])
    finally:
        import matplotlib.pyplot as plt

        plt.close("all")


def test_line_profiles_add_to_plot_uses_lateral_projection_of_3d_start_end():
    """A line profile whose start/end carry a depth (z) coordinate (as produced by
    Potential.interpolate_line(..., projected=False)) should still be drawable,
    using only the lateral (x, y) projection of the line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    array = np.arange(32, dtype=float)
    line = RealSpaceLineProfiles(
        array,
        sampling=1.0,
        metadata={"start": (1.0, 2.0, 3.0), "end": (15.0, 8.0, 20.0)},
    )

    fig, ax = plt.subplots()
    try:
        (artist,) = line.add_to_plot(ax)
        assert isinstance(artist, Line2D)
        np.testing.assert_allclose(artist.get_xdata(), [1.0, 15.0])
        np.testing.assert_allclose(artist.get_ydata(), [2.0, 8.0])
    finally:
        plt.close(fig)


def test_line_profiles_add_to_plot_missing_metadata_raises():
    array = np.arange(32, dtype=float)
    line = RealSpaceLineProfiles(array, sampling=1.0)
    with pytest.raises(RuntimeError, match="start.*end"):
        line.add_to_plot(None)


def test_line_profiles_show_logscale():
    array = np.abs(np.random.default_rng(0).standard_normal(32)) + 0.1
    line = RealSpaceLineProfiles(array, sampling=1.0)

    linear = line.show(display=False)
    assert linear.axes[0, 0].get_yscale() == "linear"

    log = line.show(logscale=True, display=False)
    assert log.axes[0, 0].get_yscale() == "log"


def test_line_profiles_show_logscale_exploded_common_scale_no_warning():
    """A log-scaled y-axis' auto-computed limits must stay positive -- a plain
    additive margin can push the lower bound to <= 0, which matplotlib then
    silently ignores with a UserWarning (regression: this used to warn on every
    logscale=True + common_scale call, exploded or not)."""
    import warnings

    from abtem.core.axes import OrdinalAxis

    rng = np.random.default_rng(0)
    array = np.stack(
        [
            np.abs(rng.standard_normal(32)) + 0.1,
            np.abs(rng.standard_normal(32)) * 5,
        ]
    )
    lines = RealSpaceLineProfiles(
        array, sampling=1.0, ensemble_axes_metadata=[OrdinalAxis(values=("a", "b"))]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vis = lines.show(
            explode=True, common_scale=True, logscale=True, display=False
        )

    for index in np.ndindex(vis.axes.shape):
        ax = vis.axes[index]
        assert ax.get_yscale() == "log"
        assert ax.get_ylim()[0] > 0


@pytest.mark.parametrize("fftshift", [True, False])
@lazy_params
@devices
def test_diffraction_patterns_interpolate_line_at_frequencies(fftshift, lazy, device):
    """Lines through grid nodes of a pattern, given in spatial frequencies,
    sample its values at those frequencies, whether the pattern is stored
    fftshifted or not. The values are defined on the centred frequency grid
    (kx_i = i * dkx, i = -n/2 ... n/2 - 1). An unshifted pattern was indexed
    as if it were shifted, half a grid away (a delta at k0 read as zero)."""
    rng = np.random.default_rng(5)
    gpts, sampling = (16, 20), (0.1, 0.08)
    centred = rng.random(gpts)  # index i <-> frequency (i - n // 2) * sampling
    array = centred if fftshift else np.fft.ifftshift(centred)
    array = array.astype(get_dtype(complex=False))
    if lazy:
        array = da.from_array(array, chunks=(8, 10))
    dp = DiffractionPatterns(
        array, sampling=sampling, fftshift=fftshift, metadata={"energy": 100e3}
    )
    dp = dp.copy_to_device(device)

    lo = [-(n // 2) * d for n, d in zip(gpts, sampling)]
    hi = [(n // 2 - 1) * d for n, d in zip(gpts, sampling)]
    j = -7  # a negative ky: stored last when unshifted
    line = dp.interpolate_line(
        start=(lo[0], j * sampling[1]), end=(hi[0], j * sampling[1]), gpts=gpts[0],
        endpoint=True,
    )
    _assert_matches_reference(_line_values(line), centred[:, j + gpts[1] // 2])

    i = 5
    line = dp.interpolate_line(
        start=(i * sampling[0], lo[1]), end=(i * sampling[0], hi[1]), gpts=gpts[1],
        endpoint=True,
    )
    _assert_matches_reference(_line_values(line), centred[i + gpts[0] // 2])


@given(
    data=st.data(), dose_per_area=abtem_st.sensible_floats(min_value=1e8, max_value=1e9)
)
@lazy_params
@devices
@pytest.mark.parametrize("measurement", [abtem_st.images])
def test_poisson_noise(data, measurement, dose_per_area, lazy, device):
    measurement = data.draw(
        measurement(lazy=lazy, device=device, min_value=0.5, min_base_side=16)
    )

    assume(isinstance(measurement, Images) or len(_scan_shape(measurement)) == 2)
    measurement = measurement.no_base_chunks()
    noisy = measurement.poisson_noise(dose_per_area=dose_per_area, samples=16).compute()

    if isinstance(measurement, Images):
        area = np.prod(measurement.extent)
        expected_total_dose = area * dose_per_area * np.prod(measurement.ensemble_shape)
        actual_total_dose = (noisy.array.mean(axis=0)).sum() / measurement.array.mean()
    else:
        area = np.prod(measurement.scan_extent)
        expected_total_dose = (
            area * dose_per_area * np.prod(measurement.ensemble_shape[:-2])
        )
        actual_total_dose = (
            noisy.array.mean(axis=0) / measurement.array.sum((-2, -1), keepdims=True)
        ).sum()

    expected_total_dose = copy_to_device(expected_total_dose, "cpu")
    actual_total_dose = copy_to_device(actual_total_dose, "cpu")

    assert np.allclose(expected_total_dose, actual_total_dose, rtol=0.1)


@given(data=st.data())
@devices
def test_diffraction_patterns_polar_binning(data, device):
    """The lazy polar_binning must compute the same bins as the eager one."""
    measurement = data.draw(
        abtem_st.diffraction_patterns(lazy=True, device=device, min_base_side=16)
    )

    nbins_radial = data.draw(
        st.integers(min_value=1, max_value=min(measurement.base_shape))
    )

    nbins_azimuthal = data.draw(
        st.integers(min_value=1, max_value=min(measurement.base_shape))
    )

    outer = data.draw(
        abtem_st.sensible_floats(
            min_value=min(
                min(measurement.max_angles), max(measurement.angular_sampling)
            ),
            max_value=min(measurement.max_angles),
        )
    )

    inner = data.draw(
        abtem_st.sensible_floats(
            min_value=0.0, max_value=max(0.0, outer - max(measurement.angular_sampling))
        )
    )

    rotation = data.draw(abtem_st.sensible_floats(min_value=0.0, max_value=360.0))
    kwargs = dict(
        nbins_radial=nbins_radial,
        nbins_azimuthal=nbins_azimuthal,
        inner=inner,
        outer=outer,
        rotation=rotation,
    )

    lazy = measurement.polar_binning(**kwargs)
    assert lazy.is_lazy
    lazy = lazy.compute()
    eager = measurement.compute().polar_binning(**kwargs)

    assert isinstance(lazy, PolarMeasurements)
    assert lazy.shape == measurement.ensemble_shape + (nbins_radial, nbins_azimuthal)
    np.testing.assert_allclose(
        asnumpy(lazy.array), asnumpy(eager.array), rtol=1e-6, atol=0
    )


@given(data=st.data())
@lazy_params
@devices
def test_diffraction_patterns_center_of_mass(data, lazy, device):
    # Property: the center of mass is a physical quantity, so it cannot depend on
    # the storage order of the pattern. Re-storing the same pattern in the other
    # order (centred <-> unshifted; unshifted is by definition the ifftshift of
    # centred) must give the same center of mass, in both units.
    measurement = data.draw(
        abtem_st.diffraction_patterns(
            lazy=lazy, min_scan_dims=1, device=device, min_base_side=16
        )
    )
    assume(len(_scan_sampling(measurement)) > 0)

    array = measurement.compute().array
    xp = get_array_module(array)
    if measurement.fftshift:
        reordered = xp.fft.ifftshift(array, axes=(-2, -1))
    else:
        reordered = xp.fft.fftshift(array, axes=(-2, -1))

    other = DiffractionPatterns(
        reordered,
        sampling=measurement.sampling,
        ensemble_axes_metadata=measurement.ensemble_axes_metadata,
        metadata=measurement.metadata,
        fftshift=not measurement.fftshift,
    )

    angular_limits = measurement.angular_limits
    for units, scale in (
        ("1/Å", max(abs(k) for limit in measurement.limits for k in limit)),
        ("mrad", max(abs(a) for limit in angular_limits for a in limit)),
    ):
        com = asnumpy(measurement.center_of_mass(units=units).compute().array)
        other_com = asnumpy(other.center_of_mass(units=units).array)
        # Only the float32 summation order differs between the two (~1e-6 of
        # the scale); a storage-order bug displaces the COM by whole pixels,
        # i.e. by multiples of 1 / (n // 2) >= 1 / 16 of the scale (the
        # strategy's base side is <= 32).
        np.testing.assert_allclose(com, other_com, rtol=0, atol=1e-4 * scale)


def _delta_diffraction_patterns(gpts, sampling, fftshift, index, device):
    # A unit delta at integer frequency index `index` (fftfreq-style: negative
    # values count from the end), i.e. at k = index * sampling. In centred storage
    # the zero frequency sits at pixel n // 2 (np.fft.fftshift convention); in
    # unshifted storage it sits at pixel 0 (np.fft.fftfreq convention).
    array = np.zeros(gpts, dtype=np.float32)
    if fftshift:
        array[gpts[0] // 2 + index[0], gpts[1] // 2 + index[1]] = 1.0
    else:
        array[index[0] % gpts[0], index[1] % gpts[1]] = 1.0

    return DiffractionPatterns(
        copy_to_device(array, device),
        sampling=sampling,
        fftshift=fftshift,
        metadata={"energy": 100e3},
    )


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("fftshift", [True, False])
@pytest.mark.parametrize(
    "gpts, sampling",
    [
        ((32, 32), (0.1, 0.1)),
        ((33, 33), (0.1, 0.1)),
        # Non-square grid and anisotropic sampling: an x/y swap of the shape or
        # of the sampling changes the answer.
        ((32, 33), (0.1, 0.12)),
    ],
)
def test_diffraction_patterns_center_of_mass_of_delta(device, fftshift, gpts, sampling):
    # The COM of a single delta is its own position: k = (3 * dkx, -2 * dky). In
    # mrad, alpha = lambda * k * 1e3 (the convention of angular_sampling).
    index = (3, -2)
    measurement = _delta_diffraction_patterns(gpts, sampling, fftshift, index, device)

    for units in ("1/Å", "mrad"):
        expected = index[0] * sampling[0] + 1.0j * index[1] * sampling[1]
        if units == "mrad":
            expected = expected * energy2wavelength(100e3) * 1e3

        com = complex(asnumpy(measurement.center_of_mass(units=units).array))

        # One nonzero pixel: the only error is float32 rounding of the coordinate
        # (~6e-8 relative); 1e-6 is ~10 float32 ulps. A one-pixel error is >= 1/3.6
        # relative.
        assert com == pytest.approx(expected, rel=1e-6), units


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("units", ["1/Å", "mrad"])
@pytest.mark.parametrize("gpts", [(32, 33), (33, 32)])
def test_diffractogram_of_plane_wave_peaks_at_its_frequency(device, units, gpts):
    # |FFT|^2 of exp(2 pi i (kx x + ky y)), with k on the DFT grid, is a single
    # delta at +k (numpy's forward-FFT sign convention), so the diffractogram's
    # center of mass is k itself, and lambda * k * 1e3 in mrad.
    sampling = (0.2, 0.25)
    kx = 3 / (gpts[0] * sampling[0])
    ky = -2 / (gpts[1] * sampling[1])
    x = np.arange(gpts[0]) * sampling[0]
    y = np.arange(gpts[1]) * sampling[1]
    image = np.exp(2j * np.pi * (kx * x[:, None] + ky * y[None])).astype(np.complex64)

    images = Images(
        copy_to_device(image, device), sampling=sampling, metadata={"energy": 100e3}
    )
    com = complex(asnumpy(images.diffractograms().center_of_mass(units=units).array))

    expected = kx + 1.0j * ky
    if units == "mrad":
        expected = expected * energy2wavelength(100e3) * 1e3

    # float32 FFT leakage off the peak is ~1e-7 relative; a one-pixel error is
    # >= 1 / 3.6 relative.
    assert com == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("fftshift", [True, False])
def test_diffraction_patterns_coordinates_match_fftfreq(device, fftshift):
    # The frequencies of an n-point DFT with real-space spacing d are
    # np.fft.fftfreq(n, d) in unshifted order, and np.fft.fftshift of that in
    # centred order. A reciprocal sampling dk corresponds to d = 1 / (n * dk).
    # Even and odd axes place the zero frequency differently.
    sampling = (0.1, 0.12)
    wavelength_mrad = energy2wavelength(100e3) * 1e3
    for gpts in ((32, 32), (33, 33), (32, 33)):
        measurement = DiffractionPatterns(
            copy_to_device(np.zeros(gpts, dtype=np.float32), device),
            sampling=sampling,
            fftshift=fftshift,
            metadata={"energy": 100e3},
        )

        for i in range(2):
            case = f"gpts={gpts}, axis {i}"
            expected = np.fft.fftfreq(gpts[i], d=1 / (gpts[i] * sampling[i]))
            if fftshift:
                expected = np.fft.fftshift(expected)

            # float64 coordinates: 1e-12 is ~1e4 ulps of |k| <= 2 1/Å.
            np.testing.assert_allclose(
                measurement.coordinates[i], expected, rtol=0, atol=1e-12, err_msg=case
            )
            # Angular coordinates follow the configured precision (float32 by
            # default, ~6e-8 relative); 1e-6 of a pixel is far below a 1-pixel
            # error.
            np.testing.assert_allclose(
                asnumpy(measurement.angular_coordinates[i]),
                expected * wavelength_mrad,
                rtol=1e-6,
                atol=1e-6 * wavelength_mrad * sampling[i],
                err_msg=case,
            )


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_diffraction_patterns_center_of_mass_is_normalized(device):
    # A center of mass is a normalized (intensity-weighted average) quantity, so
    # scaling the total intensity of a diffraction pattern must not change the
    # computed center of mass. This did not hold before the sum was normalized by
    # the total captured intensity: https://github.com/abTEM/abTEM/discussions/402
    # Storage order, odd and even grids and units are covered exactly by
    # test_diffraction_patterns_center_of_mass_of_delta.
    #
    # A Gaussian sampled symmetrically about pixel (n // 2 + shift) has its COM
    # exactly at that pixel, i.e. at k = shift * sampling, provided it is neither
    # truncated nor wrapped: the nearest edge is >= 32 - 10 = 22 px = 7.3 sigma
    # away, where the tail is exp(-7.3**2 / 2) ~ 3e-12.
    gpts = 64
    sampling = 0.4436
    sigma = 3.0
    shift = (-10, 7)

    i, j = np.mgrid[0:gpts, 0:gpts]
    disk = np.exp(
        -((i - gpts // 2 - shift[0]) ** 2 + (j - gpts // 2 - shift[1]) ** 2)
        / (2 * sigma**2)
    )
    expected = (shift[0] * sampling) + 1.0j * (shift[1] * sampling)

    for captured_fraction in (1.0, 0.5, 0.1):
        measurement = DiffractionPatterns(
            copy_to_device(
                (disk / disk.sum() * captured_fraction).astype(np.float32), device
            ),
            sampling=sampling,
            fftshift=True,
            metadata={"energy": 100e3},
        )

        com = complex(asnumpy(measurement.center_of_mass().array))

        # float32 sums over ~4e3 pixels: ~1e-6 relative. A one-pixel error is
        # 1 / |shift| = 1 / 12.2 ~ 8% relative.
        assert abs(com - expected) < 1e-4 * abs(expected), captured_fraction


@lazy_params
@devices
def test_diffraction_patterns_integrated_center_of_mass(lazy, device):
    # Patterns whose center of mass at scan position r is the gradient of a
    # band-limited periodic field phi(r), which the iCOM must give back (up to the
    # constant that makes each image's minimum zero): the Fourier-space
    # integration is exact for a field on the DFT grid. Each pattern has unit
    # total intensity on the zero-frequency pixel and its x and y neighbours,
    # which carry the weights g_x / dk and g_y / dk. The second member of the
    # ensemble holds twice the gradient.
    scan_gpts, scan_sampling, dk = (12, 10), (0.3, 0.25), 0.5
    extent = [n * d for n, d in zip(scan_gpts, scan_sampling)]
    x, y = np.meshgrid(
        *(np.arange(n) * d for n, d in zip(scan_gpts, scan_sampling)), indexing="ij"
    )
    u, v = 2 * np.pi * x / extent[0], 2 * np.pi * y / extent[1]
    phi = 0.1 * np.cos(u + 2 * v) + 0.05 * np.sin(2 * u - v)
    gx = (-0.1 * np.sin(u + 2 * v) + 0.1 * np.cos(2 * u - v)) * 2 * np.pi / extent[0]
    gy = (-0.2 * np.sin(u + 2 * v) - 0.05 * np.cos(2 * u - v)) * 2 * np.pi / extent[1]

    array = np.zeros((2,) + scan_gpts + (8, 8))
    for member, scale in enumerate((1.0, 2.0)):
        array[member, ..., 5, 4] = scale * gx / dk
        array[member, ..., 4, 5] = scale * gy / dk
        array[member, ..., 4, 4] = 1 - scale * (gx + gy) / dk
    array = array.astype(np.float32)
    if lazy:
        array = da.from_array(array, chunks=(1, 6, 5, -1, -1))
    measurement = DiffractionPatterns(
        copy_to_device(array, device),
        sampling=dk,
        fftshift=True,
        ensemble_axes_metadata=[
            OrdinalAxis(values=(0, 1)),
            ScanAxis(sampling=scan_sampling[0]),
            ScanAxis(sampling=scan_sampling[1]),
        ],
        metadata={"energy": 100e3},
    )

    icom = measurement.integrated_center_of_mass()

    assert isinstance(icom, Images)
    assert icom.is_lazy == lazy
    expected = np.stack([scale * phi - (scale * phi).min() for scale in (1.0, 2.0)])
    # float32 patterns: ~1e-6 of the field; a field integrated along the wrong
    # axis or with the wrong sampling is wrong by its own magnitude.
    np.testing.assert_allclose(
        asnumpy(icom.compute().array), expected, rtol=0, atol=1e-4 * expected.max()
    )


@pytest.mark.parametrize("chunks", [((2, 1), 16, 20), ((1, 1, 1), 16, 20)])
def test_integrate_gradient_offset_is_per_member(chunks):
    rng = np.random.default_rng(0)
    gradient = rng.normal(size=(3, 16, 20)) + 1j * rng.normal(size=(3, 16, 20))
    gradient *= np.array([1.0, 5.0, 0.3])[:, None, None]
    kwargs = dict(sampling=0.1, ensemble_axes_metadata=[OrdinalAxis(values=(0, 1, 2))])

    eager = Images(gradient, **kwargs).integrate_gradient()
    lazy = Images(da.from_array(gradient, chunks=chunks), **kwargs).integrate_gradient()

    np.testing.assert_allclose(eager.array.min(axis=(-2, -1)), 0.0, atol=1e-12)
    np.testing.assert_allclose(lazy.compute().array, eager.array, atol=1e-12)


@given(data=st.data())
@lazy_params
@devices
def test_diffraction_patterns_bandlimit(data, lazy, device):
    measurement = data.draw(
        abtem_st.diffraction_patterns(lazy=lazy, device=device, min_base_side=16)
    )
    outer = data.draw(
        abtem_st.sensible_floats(min_value=0.0, max_value=min(measurement.max_angles))
    )
    inner = data.draw(abtem_st.sensible_floats(min_value=0.0, max_value=outer))
    original = asnumpy(measurement.copy().compute().array)

    # Oracle: the scattering angle of each pixel from np.fft.fftfreq (see
    # test_diffraction_patterns_coordinates_match_fftfreq); bandlimit keeps
    # inner < alpha < outer and zeroes the rest. Pixels within rounding of an
    # edge could go either way and are left out of the comparison.
    wavelength_mrad = energy2wavelength(measurement.metadata["energy"]) * 1e3
    angles = []
    for n, dk in zip(measurement.base_shape, measurement.sampling):
        k = np.fft.fftfreq(n, d=1 / (n * dk))
        angles.append((np.fft.fftshift(k) if measurement.fftshift else k))
    alpha = np.hypot(angles[0][:, None], angles[1][None]) * wavelength_mrad
    keep = (alpha > inner) & (alpha < outer)
    tolerance = 1e-5 * alpha.max()
    certain = (np.abs(alpha - inner) > tolerance) & (np.abs(alpha - outer) > tolerance)

    bandlimited = measurement.bandlimit(inner, outer)
    assert bandlimited.is_lazy == lazy
    values = asnumpy(bandlimited.compute().array)
    np.testing.assert_array_equal(
        values[..., certain], (original * keep)[..., certain]
    )

    # Without a semiangle_cutoff in the metadata, block_direct zeroes only the
    # zero-angle pixel.
    blocked = asnumpy(measurement.block_direct().compute().array)
    np.testing.assert_array_equal(blocked, original * (alpha > 0))


@settings(deadline=None, max_examples=10)
@given(data=st.data(), sigma=_sigma_strategy(max_value=2.0))
@lazy_params
@devices
def test_diffraction_patterns_gaussian_source_size(data, sigma, lazy, device):
    measurement = data.draw(
        abtem_st.diffraction_patterns(
            lazy=lazy, min_scan_dims=2, device=device, min_base_side=16
        )
    )
    assume(len(_scan_sampling(measurement)) > 1)
    original = asnumpy(measurement.copy().compute().array).astype(np.float64)

    # Oracle: a periodic Gaussian filter over the first two scan axes, with sigma
    # in units of each axis' own scan sampling, and no smoothing of the other
    # ensemble axes or within the patterns.
    sigma_pixels = [0.0] * original.ndim
    scan_axes = [
        i
        for i, axis in enumerate(measurement.ensemble_axes_metadata)
        if isinstance(axis, ScanAxis)
    ][:2]
    for i in scan_axes:
        sigma_pixels[i] = sigma / measurement.ensemble_axes_metadata[i].sampling
    expected = scipy.ndimage.gaussian_filter(original, sigma_pixels, mode="wrap")

    filtered = measurement.gaussian_source_size(sigma)
    assert filtered.is_lazy == lazy
    # float32 data in [0, 1).
    np.testing.assert_allclose(
        asnumpy(filtered.compute().array), expected, rtol=0, atol=1e-5
    )


@settings(suppress_health_check=(HealthCheck.data_too_large,))
@given(data=st.data())
@lazy_params
@devices
def test_polar_measurements_integrate(data, lazy, device):
    measurement = data.draw(abtem_st.polar_measurements(lazy=lazy, device=device))
    assume(len(_scan_shape(measurement)) > 0)

    radial_outer = data.draw(
        abtem_st.sensible_floats(min_value=0.0, max_value=measurement.outer_angle)
    )
    radial_inner = data.draw(
        abtem_st.sensible_floats(min_value=0.0, max_value=radial_outer)
    )
    radial_limits = data.draw(
        st.one_of(st.just((radial_inner, radial_outer)), st.none())
    )

    # Azimuthal limits are in radians.
    azimuthal_outer = data.draw(
        abtem_st.sensible_floats(min_value=0.0, max_value=2 * np.pi)
    )
    azimuthal_inner = data.draw(
        abtem_st.sensible_floats(min_value=0.0, max_value=azimuthal_outer)
    )
    azimuthal_limits = data.draw(
        st.one_of(st.just((azimuthal_inner, azimuthal_outer)), st.none())
    )

    # Oracle: the documented rule, as masks over the bins. A bin is included if
    # its center lies in [lower, upper) of the limits, the azimuth modulo 2 pi.
    # Draws with a center within rounding of a limit are rejected.
    original = asnumpy(measurement.copy().compute().array).astype(np.float64)
    radial_centers = (
        measurement.radial_offset
        + (np.arange(measurement.shape[-2]) + 0.5) * measurement.radial_sampling
    )
    azimuthal_centers = (
        measurement.azimuthal_offset
        + (np.arange(measurement.shape[-1]) + 0.5) * measurement.azimuthal_sampling
    )
    for limit in (radial_inner, radial_outer):
        assume(np.abs(radial_centers - limit).min() > 1e-9 * (1 + abs(limit)))
    radial_mask = (radial_centers >= radial_inner) & (radial_centers < radial_outer)

    if azimuthal_limits is None or azimuthal_outer - azimuthal_inner >= 2 * np.pi:
        azimuthal_mask = np.ones(len(azimuthal_centers), dtype=bool)
    else:
        offsets = (azimuthal_centers - azimuthal_inner) % (2 * np.pi)
        span = azimuthal_outer - azimuthal_inner
        assume(np.abs(offsets - span).min() > 1e-9)
        assume(np.abs(offsets - 2 * np.pi).min() > 1e-9)
        azimuthal_mask = offsets < span

    # The (first two) scan axes become the base axes of the result, last.
    scan_axes = [
        i
        for i, axis in enumerate(measurement.ensemble_axes_metadata)
        if isinstance(axis, ScanAxis)
    ][:2]

    def assert_matches(result, mask, case):
        expected = np.moveaxis(
            (original * mask).sum(axis=(-2, -1)),
            scan_axes,
            range(-len(scan_axes), 0),
        )
        np.testing.assert_allclose(
            asnumpy(result.compute().array),
            expected,
            rtol=1e-5,
            atol=1e-5,
            err_msg=case,
        )

    radial_selection = radial_mask if radial_limits is not None else True
    selected = np.outer(radial_selection & np.ones_like(radial_mask), azimuthal_mask)
    integrated = measurement.integrate(
        radial_limits=radial_limits, azimuthal_limits=azimuthal_limits
    )
    assert integrated.is_lazy == lazy
    assert_matches(integrated, selected, "integrate")
    assert_matches(
        measurement.integrate_radial(radial_inner, radial_outer),
        radial_mask[:, None],
        "integrate_radial",
    )

    max_region = int(np.prod(tuple(n - 1 for n in measurement.shape[-2:])))
    detector_regions = st.lists(
        min_size=0,
        max_size=max_region,
        elements=st.integers(min_value=0, max_value=max_region),
        unique=True,
    )
    regions = data.draw(detector_regions)
    region_mask = np.zeros(measurement.shape[-2:], dtype=bool)
    region_mask.flat[regions] = True
    assert_matches(
        measurement.integrate(detector_regions=regions), region_mask, "regions"
    )


@given(data=st.data())
@lazy_params
@devices
def test_line_profiles_interpolate(data, lazy, device):
    # Interpolating to twice the points puts every second point on an old grid
    # node, where the spline reproduces the data, over the same extent. A shift
    # of the new grid by any fraction of a sample moves these points off the
    # nodes; the data are random in [0, 1), so 1e-5 is far below that error.
    measurement = data.draw(abtem_st.line_profiles(lazy=lazy, device=device))
    n = measurement.base_shape[0]
    original = asnumpy(measurement.copy().compute().array)

    interpolated = measurement.interpolate(gpts=2 * n)

    assert interpolated.is_lazy == lazy
    assert np.isclose(interpolated.extent, measurement.extent)
    assert np.isclose(interpolated.sampling, measurement.sampling / 2)
    values = asnumpy(interpolated.compute().array)
    assert values.shape == original.shape[:-1] + (2 * n,)
    np.testing.assert_allclose(values[..., ::2], original, rtol=1e-5, atol=1e-5)


@given(data=st.data(), reps=st.integers(min_value=1, max_value=3))
@lazy_params
@devices
def test_line_profiles_tile(data, reps, lazy, device):
    # Oracle: np.tile along the base axis only.
    measurement = data.draw(abtem_st.line_profiles(lazy=lazy, device=device))
    original = asnumpy(measurement.copy().compute().array)

    tiled = measurement.tile(reps)

    assert tiled.is_lazy == lazy
    assert np.isclose(tiled.extent, reps * measurement.extent)
    expected = np.tile(original, (1,) * (original.ndim - 1) + (reps,))
    np.testing.assert_array_equal(asnumpy(tiled.compute().array), expected)


@pytest.mark.parametrize(
    "shape, sampling, new_sampling, new_shape",
    [
        # 10.8 / 0.3 is 36.00000000000001 in floats; the images still have 36 pixels.
        ((10, 5), 1.08, 0.3, (36, 18)),
        # The extent 3 * 0.1 is 0.30000000000000004; at its own sampling the image
        # keeps its 3 pixels.
        ((2, 3), 0.1, 0.1, (2, 3)),
    ],
)
@pytest.mark.parametrize("method", ["fft", "spline"])
def test_images_interpolate_to_a_sampling_that_divides_the_extent(
    shape, sampling, new_sampling, new_shape, method
):
    images = Images(np.random.default_rng(0).random(shape), sampling=sampling)
    assert images.interpolate(sampling=new_sampling, method=method).shape == new_shape


def test_line_profiles_interpolate_to_a_sampling_that_divides_the_extent():
    profiles = RealSpaceLineProfiles(np.random.default_rng(0).random(10), sampling=1.08)
    assert profiles.interpolate(sampling=0.3).shape == (36,)


@pytest.mark.parametrize("lazy", [False, True])
def test_interpolate_line_of_zero_length(lazy):
    # Without a width, a line of zero length is the value at its point, with or
    # without the endpoint; there is no direction to average a width across.
    array = np.random.default_rng(0).random((40, 40))
    images = Images(array, sampling=0.1)
    if lazy:
        images = images.ensure_lazy()

    expected = scipy.ndimage.map_coordinates(array, [[10.0], [10.0]], order=3)
    for endpoint in (False, True):
        profile = images.interpolate_line(
            start=(1, 1), end=(1, 1), sampling=0.1, endpoint=endpoint
        )
        assert profile.shape == (1,), endpoint
        np.testing.assert_allclose(
            profile.compute().array, expected, rtol=1e-10, err_msg=str(endpoint)
        )

    with pytest.raises(ValueError, match="zero length cannot be averaged"):
        images.interpolate_line(start=(1, 1), end=(1, 1), sampling=0.1, width=0.3)


def test_interpolating_to_a_sampling_far_above_the_extent_gives_one_point():
    images = Images(np.random.default_rng(0).random((10, 5)), sampling=1.08)
    assert images.interpolate(sampling=1e9).shape == (1, 1)
    profiles = RealSpaceLineProfiles(np.random.default_rng(0).random(10), sampling=1.08)
    assert profiles.interpolate(sampling=1e9).shape == (1,)


@lazy_params
def test_line_profiles_interpolate_comparison(lazy):
    # A periodic field with a few Fourier components on a square 4 x 4 Å cell
    # sampled anisotropically. The default line runs along y at x = 0 over one
    # period, so its profile is periodic too. Taking the line and then
    # interpolating it (2-D and 1-D splines), or interpolating the image (FFT,
    # exact for a band-limited field) and then taking the line, must both give
    # the field along the line: the spline path to its own error of 3e-3 of the
    # amplitude, the FFT path to float32 rounding (5e-7). A line displaced by
    # 0.1 Å is wrong by about 0.1 of the amplitude.
    length, gpts = 4.0, (40, 32)

    def field(x, y):
        return np.cos(2 * np.pi * (2 * x + y + 0.4) / length) + 0.5 * np.sin(
            2 * np.pi * (x - 3 * y) / length
        )

    axes = [np.arange(n) * length / n for n in gpts]
    images = Images(
        field(*np.meshgrid(*axes, indexing="ij")),
        sampling=tuple(length / n for n in gpts),
    )
    if lazy:
        images = images.lazy()

    expected = field(0.0, np.arange(400) * 0.01)
    for name, profile, rel in (
        ("line, then interpolate", images.interpolate_line().interpolate(0.01), 1e-2),
        ("interpolate, then line", images.interpolate(0.01).interpolate_line(), 1e-5),
    ):
        assert profile.is_lazy == lazy, name
        np.testing.assert_allclose(
            asnumpy(profile.compute().array),
            expected,
            rtol=0,
            atol=rel * np.abs(expected).max(),
            err_msg=name,
        )


def _periodic_spline_interpolate(array, gpts, order, lazy, device):
    images = abtem.Images(copy_to_device(array, device), sampling=0.1)
    if lazy:
        images = images.lazy()
    interpolated = images.interpolate(
        gpts=gpts, method="spline", boundary="periodic", order=order
    )
    return asnumpy(interpolated.compute().array)


@devices
@lazy_params
@pytest.mark.parametrize("order", [2, 3])
def test_periodic_spline_interpolation_is_invariant_to_whole_pixel_rolls(
    lazy, order, device
):
    # A periodic interpolant commutes with rolling the image by whole pixels. The
    # image has 40 x 30 pixels and is interpolated to 80 x 90, so one old pixel is
    # 2 new pixels along x and 3 along y and the rolled output is a whole-pixel roll.
    array = np.random.default_rng(0).random((40, 30))

    interpolated_roll = _periodic_spline_interpolate(
        np.roll(array, (5, 7), axis=(0, 1)), (80, 90), order, lazy, device
    )
    rolled_interpolation = np.roll(
        _periodic_spline_interpolate(array, (80, 90), order, lazy, device),
        (10, 21),
        axis=(0, 1),
    )

    # The two sides agree to within 20 eps of the data scale in the dtype the device
    # stores (float64 on the CPU, float32 on Metal and torch); the tolerance of 200 eps
    # leaves a margin of 10 over that, and a roll that is off by one pixel differs by
    # about 0.5 of the data scale.
    eps = np.finfo(interpolated_roll.dtype).eps
    np.testing.assert_allclose(
        interpolated_roll, rolled_interpolation, rtol=0, atol=200 * eps * array.max()
    )


@devices
@lazy_params
@pytest.mark.parametrize("order", [2, 3])
def test_periodic_spline_interpolation_reproduces_a_band_limited_field(
    lazy, order, device
):
    # Interpolating a periodic field with a few Fourier components from 40 x 30 to
    # 53 x 41 points (a factor that is not an integer) must give the field itself at
    # the new positions j * extent / gpts. A constant shift of the coordinates, which
    # a roll test does not see, moves the result by up to 0.2 of the amplitude for a
    # shift of half a pixel. The spline's own error is 9e-4 at order 2 and 2e-4 at
    # order 3.
    extent = (4.0, 3.0)
    gpts, new_gpts = (40, 30), (53, 41)

    def field(x, y):
        return np.cos(2 * np.pi * (2 * x / extent[0] + y / extent[1] + 0.1)) + 0.5 * (
            np.sin(2 * np.pi * (x / extent[0] - 3 * y / extent[1]))
        )

    def sample(points):
        axes = [np.arange(n) * length / n for n, length in zip(points, extent)]
        return field(*np.meshgrid(*axes, indexing="ij"))

    sampling = tuple(e / n for e, n in zip(extent, gpts))
    images = abtem.Images(copy_to_device(sample(gpts), device), sampling=sampling)
    if lazy:
        images = images.lazy()
    interpolated = images.interpolate(
        gpts=new_gpts, method="spline", boundary="periodic", order=order
    ).compute()

    expected = sample(new_gpts)
    np.testing.assert_allclose(
        asnumpy(interpolated.array),
        expected,
        rtol=0,
        atol=2e-3 * np.abs(expected).max(),
    )


_GRID_SPLIT_PATTERN_OPERATIONS = {
    "bandlimit": lambda patterns: patterns.bandlimit(0, 10),
    "block_direct": lambda patterns: patterns.block_direct(),
    "crop": lambda patterns: patterns.crop(10),
    "interpolate": lambda patterns: patterns.interpolate(0.03),
    "index_diffraction_spots": lambda patterns: patterns.index_diffraction_spots(
        cell=4.0
    ),
}


@pytest.mark.parametrize("operation", list(_GRID_SPLIT_PATTERN_OPERATIONS))
@pytest.mark.parametrize(
    "chunks",
    [
        (3, 17, 21),
        (3, 9, 21),
        (3, 17, 11),
        (1, (10, 7), (4, 4, 13)),
    ],
    ids=["unsplit", "split_first_axis", "split_second_axis", "split_both"],
)
@devices
def test_lazy_diffraction_patterns_split_along_the_grid_match_eager(
    device, chunks, operation
):
    """A lazy operation on diffraction patterns whose grid is in several dask
    chunks gives the eager result: the grid is gathered into one chunk first."""
    shape = (3, 17, 21)
    array = np.random.default_rng(2).random(shape).astype(np.float32)
    kwargs = dict(
        sampling=0.05,
        metadata={"energy": 1e5, "semiangle_cutoff": 10.0},
        ensemble_axes_metadata=[OrdinalAxis(values=(0, 1, 2))],
    )
    eager = DiffractionPatterns(copy_to_device(array, device), **kwargs)
    lazy = DiffractionPatterns(
        copy_to_device(da.from_array(array, chunks=chunks), device), **kwargs
    )
    apply = _GRID_SPLIT_PATTERN_OPERATIONS[operation]

    with abtem.config.set({"fft": "numpy"}):
        expected = apply(eager)
        result = apply(lazy)
        assert result.is_lazy
        computed = result.copy().compute(progress_bar=False)

    expected_array = asnumpy(expected.array)
    assert computed.array.shape == expected_array.shape
    np.testing.assert_allclose(
        asnumpy(computed.array),
        expected_array,
        rtol=0,
        atol=1e-5 * np.abs(expected_array).max(),
    )


@lazy_params
@devices
@pytest.mark.parametrize(
    "dtype, shape, tolerance",
    [("float32", (2, 512, 515), 2e-6), ("float64", (2, 64, 67), 1e-12)],
)
def test_diffraction_patterns_interpolate_is_linear_interpolation(
    dtype, shape, tolerance, lazy, device
):
    # Linear interpolation on the centred frequency axes, renormalized to the
    # input's total as interpolate does. The new sampling is finer than the old
    # one, so the output has pixels beyond the input's frequency range on both
    # sides of both axes; they take the value of the edge node, which is the
    # interpolation at the frequency clipped to the input's range. The tolerance,
    # relative to the maximum, is a few float32 epsilons for float32.
    if dtype == "float64":
        skip_float64_on_single_precision_arrays(device)
    sampling, new_sampling = (0.01, 0.0093), 0.007
    patterns = _random_patterns(shape, sampling, dtype, lazy, device)

    interpolated = patterns.interpolate(sampling=new_sampling)

    values = asnumpy(interpolated.copy().compute().array)
    assert values.dtype == np.dtype(dtype)
    k = [
        np.fft.fftshift(np.fft.fftfreq(n, 1 / (n * d)))
        for n, d in zip(shape[1:], sampling)
    ]
    k_new = [
        np.fft.fftshift(np.fft.fftfreq(n, 1 / (n * d)))
        for n, d in zip(interpolated.base_shape, interpolated.sampling)
    ]
    assert all((q < p[0]).any() and (q > p[-1]).any() for q, p in zip(k_new, k))
    k_new = [np.clip(q, p[0], p[-1]) for q, p in zip(k_new, k)]
    points = np.stack(np.meshgrid(*k_new, indexing="ij"), -1)
    for member, pattern in enumerate(asnumpy(patterns.copy().compute().array)):
        expected = scipy.interpolate.RegularGridInterpolator(
            k, pattern.astype(np.float64)
        )(points)
        found = values[member].astype(np.float64)
        expected *= found.sum() / expected.sum()
        np.testing.assert_allclose(
            found, expected, rtol=0, atol=tolerance * found.max()
        )


@lazy_params
@devices
def test_polar_binning_of_complex_diffraction_patterns_points_to_the_intensity(
    lazy, device
):
    array = np.ones((2, 32, 32), dtype=np.complex64)
    if lazy:
        array = da.from_array(array, chunks=(1, -1, -1))
    patterns = DiffractionPatterns(
        array,
        sampling=0.1,
        fftshift=True,
        ensemble_axes_metadata=[OrdinalAxis(values=(0, 1))],
        metadata={"energy": 100e3},
    ).copy_to_device(device)

    with pytest.raises(TypeError, match=r"\.intensity\(\)"):
        patterns.polar_binning(2, 4)
    assert patterns.intensity().polar_binning(2, 4).shape == (2, 2, 4)


@given(
    gpts=st.integers(min_value=16, max_value=32),
    extent=st.floats(min_value=5, max_value=10),
)
def test_diffraction_patterns_interpolate_uniform(gpts, extent):
    probe = Probe(
        energy=100e3, semiangle_cutoff=20, extent=extent, gpts=gpts, soft=False
    )
    diffraction_patterns = probe.build().diffraction_patterns(max_angle=None)
    probe.gpts = (gpts * 2, gpts)
    probe.extent = (extent * 2, extent)
    interpolated_diffraction_patterns = (
        probe.build().diffraction_patterns(max_angle=None).interpolate("uniform")
    )
    assert np.allclose(
        interpolated_diffraction_patterns.array, diffraction_patterns.array
    )


def _random_patterns(shape, sampling, dtype, lazy, device):
    array = np.random.default_rng(1).random(shape).astype(dtype)
    if lazy:
        array = da.from_array(array, chunks=(1, -1, -1))
    return DiffractionPatterns(
        array,
        sampling=sampling,
        fftshift=True,
        ensemble_axes_metadata=[OrdinalAxis(values=tuple(range(shape[0])))],
        metadata={"energy": 100e3},
    ).copy_to_device(device)


@lazy_params
@devices
@pytest.mark.parametrize("gpts", [(32, 30), 32])
def test_diffraction_patterns_interpolate_to_gpts_keeps_the_angular_extent(
    gpts, lazy, device
):
    patterns = _random_patterns((2, 64, 67), (0.01, 0.0093), "float32", lazy, device)

    interpolated = patterns.interpolate(gpts=gpts)

    new_gpts = (gpts,) * 2 if np.isscalar(gpts) else gpts
    assert interpolated.base_shape == new_gpts
    np.testing.assert_allclose(
        interpolated.sampling,
        (0.01 * 64 / new_gpts[0], 0.0093 * 67 / new_gpts[1]),
        rtol=1e-12,
    )
    computed = asnumpy(interpolated.copy().compute().array)
    assert computed.shape == (2,) + new_gpts
    # the grid of a requested sampling that has the same extent
    by_sampling = patterns.interpolate(sampling=interpolated.sampling)
    np.testing.assert_array_equal(computed, asnumpy(by_sampling.copy().compute().array))


@lazy_params
@devices
@pytest.mark.parametrize("pair", [tuple, list])
def test_diffraction_patterns_interpolate_to_two_samplings(lazy, device, pair):
    patterns = _random_patterns((2, 64, 67), (0.01, 0.0093), "float32", lazy, device)

    interpolated = patterns.interpolate(sampling=pair((0.0131, 0.012)))

    assert interpolated.sampling == (0.0131, 0.012)
    assert interpolated.base_shape == (49, 52)
    assert interpolated.copy().compute().array.shape == (2, 49, 52)


_DISC_SIGMA = 1.0
_DISC_SAMPLING = (0.02, 0.03)
_DISC_GPTS = (500, 333)


@given(
    position=st.tuples(
        st.floats(min_value=0.0, max_value=_DISC_GPTS[0] * _DISC_SAMPLING[0]),
        st.floats(min_value=0.0, max_value=_DISC_GPTS[1] * _DISC_SAMPLING[1]),
    ),
    radius=st.floats(min_value=0.5 * _DISC_SIGMA, max_value=3.0 * _DISC_SIGMA),
)
def test_integrate_disc(position, radius):
    """A disc of radius R centred on a 2-D Gaussian blob of width σ (anywhere
    in the periodic image, including across its border) captures the
    fraction 1 - exp(-R²/2σ²) of the blob's total.

    Tolerance: integrate_disc anti-aliases the disc edge with a linear ramp
    one mean pixel (d = 0.025 Å) wide, which can grow the effective radius by
    at most d/2; the fraction then changes by at most
    (d/2) max_R dF/dR = (d/2σ) e^(-1/2) ≈ 0.30 d/σ = 0.0075 (σ = 1 Å). The
    sampling is anisotropic, so an x/y sampling mix-up misplaces the disc.
    """
    array = _periodic_gaussian_blob(_DISC_GPTS, _DISC_SAMPLING, position, _DISC_SIGMA)
    array /= array.sum()
    measurement = Images(array, sampling=_DISC_SAMPLING)

    captured = measurement.integrate_disc(position=position, radius=radius)

    expected = 1 - np.exp(-(radius**2) / (2 * _DISC_SIGMA**2))
    tolerance = 0.30 * np.mean(_DISC_SAMPLING) / _DISC_SIGMA
    assert abs(captured - expected) < tolerance


# @given(sigma=st.floats(min_value=.1, max_value=.5),
#        outer=st.floats(min_value=10., max_value=100))
# def test_gaussian_source_size_order(sigma, outer):
#     diffraction_patterns = from_zarr('data/silicon_diffraction_patterns.zarr').compute()
#     image1 = diffraction_patterns.gaussian_source_size(sigma).integrate_radial(0, outer)
#     image2 = diffraction_patterns.integrate_radial(0, outer).gaussian_filter(sigma)
#     assert np.allclose(image1.array, image2.array)


def test_diffraction_patterns_metric_detector_binning():
    """Annular binning of a DiffractionPatterns uses the reciprocal metric when a
    non-orthogonal cell is present, and is unchanged (bit-exact) otherwise."""
    rng = np.random.default_rng(0)
    arr = rng.random((64, 64)).astype(np.float32)
    a = 20.0
    cell = (
        (a, 0.0),
        (a * np.cos(np.deg2rad(60)), a * np.sin(np.deg2rad(60))),
    )
    sampling = (1 / a, 1 / a)  # reciprocal sampling = 1 / extent

    skew = DiffractionPatterns(
        arr, sampling=sampling, metadata={"energy": 100e3, "cell": cell}
    )
    ortho = DiffractionPatterns(arr, sampling=sampling, metadata={"energy": 100e3})

    # a mid-range annulus selects different pixels under the metric vs the oblique angle
    s = float(np.array(skew.integrate_radial(20.0, 50.0).array))
    o = float(np.array(ortho.integrate_radial(20.0, 50.0).array))
    assert np.isfinite(s) and np.isfinite(o)
    assert not np.isclose(s, o)

    # flexible + segmented binning also run on a skewed pattern
    assert skew.radial_binning(step_size=10.0, inner=0.0, outer=50.0).array.shape == (5, 1)
    assert skew.polar_binning(3, 4, inner=0.0, outer=50.0).array.shape == (3, 4)


def test_diffraction_patterns_to_cartesian():
    """A skewed diffraction pattern resamples onto a regular Cartesian grid with the
    central beam centred; an orthogonal pattern is returned unchanged."""
    a = 12.0
    cell = (
        (a, 0.0),
        (a * np.cos(np.deg2rad(60)), a * np.sin(np.deg2rad(60))),
    )
    sampling = (1 / a, 1 / a)
    # a single bright pixel away from the corner, on a skewed grid
    arr = np.zeros((48, 48), dtype=np.float32)
    arr[0, 0] = 1.0  # the direct (zero-frequency) beam in fft order
    dp = DiffractionPatterns(
        arr, sampling=sampling, fftshift=False, metadata={"energy": 100e3, "cell": cell}
    )

    cart = dp.to_cartesian()
    assert "cell" not in cart.metadata
    cart_arr = np.asarray(cart.array)
    # the direct beam must sit at the centre of the Cartesian (fftshifted) pattern
    center = (cart_arr.shape[0] // 2, cart_arr.shape[1] // 2)
    assert np.unravel_index(np.argmax(cart_arr), cart_arr.shape) == center

    # orthogonal pattern -> identity
    ortho = DiffractionPatterns(arr, sampling=sampling, metadata={"energy": 100e3})
    assert ortho.to_cartesian() is ortho


@pytest.mark.parametrize("width", [0.0, 1.5])
def test_skew_image_interpolate_line_follows_the_physical_positions(width):
    """On a skewed cell pixel (i, j) sits at i a1 / n1 + j a2 / n2. A cell-periodic
    wave along b1, interpolated along b1, is constant across the line, so averaging
    over a width leaves it unchanged. Measured before the fix (fractional
    coordinates through the transposed inverse cell, perpendicular samples in
    unskewed pixel steps): off by up to 1.8 on values of magnitude 1, with and
    without a width, against 1e-4 (cubic interpolation of 32 pixels per period)."""
    a = 8.0
    cell = np.array([[a, 0.0], [-a / 2, a * 3**0.5 / 2]])
    b1 = np.linalg.inv(cell).T[0]
    n = 64
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    r = (i / n)[..., None] * cell[0] + (j / n)[..., None] * cell[1]
    image = Images(
        np.cos(2 * np.pi * r @ b1), sampling=(a / n, a / n), metadata={"cell": cell}
    )

    start = np.array([1.0, 2.0])
    end = start + 1.7 * b1 / np.sum(b1**2)  # 1.7 periods along b1
    line = image.interpolate_line(start, end, gpts=9, endpoint=True, width=width)

    points = np.linspace(start, end, 9)
    np.testing.assert_allclose(
        np.asarray(line.array), np.cos(2 * np.pi * points @ b1), atol=1e-4
    )


def test_skew_diffraction_to_cartesian_and_indexing():
    """to_cartesian resamples a skew pattern onto an orthogonal grid, and
    index_diffraction_spots reads symmetry-equivalent reflections equally."""
    from ase import Atoms
    from ase.cell import Cell

    import abtem

    a, cz, nz = 3.0, 2.0, 8
    cell = np.array(
        [[a, 0, 0], [a * np.cos(np.deg2rad(60)), a * np.sin(np.deg2rad(60)), 0], [0, 0, cz]]
    )
    atoms = Atoms("C", cell=cell, pbc=True, positions=[(0, 0, 0)]) * (1, 1, nz)
    dp = (
        abtem.PlaneWave(energy=100e3)
        .multislice(abtem.Potential(atoms, gpts=(120, 120), slice_thickness=cz))
        .compute()
        .diffraction_patterns(max_angle="full", fftshift=True)
    )
    assert "cell" in dp.metadata

    # to_cartesian returns an orthogonal pattern (no cell) of the requested shape
    cart = dp.to_cartesian()
    assert "cell" not in cart.metadata
    assert cart.array.shape == dp.array.shape

    # the six first-order hexagonal reflections must be indexed with equal intensity
    idx = dp.index_diffraction_spots(cell=Cell(cell))
    hkl = np.asarray(idx.miller_indices)
    inten = np.asarray(idx.array).ravel()

    def intensity(h):
        m = np.all(hkl == np.array(h), axis=1)
        return float(inten[m][0])

    six = [intensity(h) for h in [(1, 0, 0), (0, 1, 0), (1, 1, 0), (-1, 0, 0), (0, -1, 0), (-1, -1, 0)]]
    # equal to the skew multislice numerical floor (~1e-5); the broken
    # (non-metric) mapping gave a spread of order 1.
    assert (max(six) - min(six)) / np.mean(six) < 1e-3


@devices
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("weighting_function", ["step", "gaussian"])
@pytest.mark.parametrize("single_pass", [True, False])
def test_azimuthal_average_of_a_skew_pattern_uses_the_reciprocal_metric(
    single_pass, weighting_function, lazy, device, monkeypatch
):
    """On a skewed cell the radius of pixel (h1, h2) is |h1 b1 + h2 b2|, not
    sqrt(h1^2 + h2^2) in pixel units. The expectation is a NumPy average over that
    radius; it differs from the average of the same data on a square grid, so a
    single-pass or bin-by-bin average that falls back to the pixel-unit radii fails."""
    monkeypatch.setattr(abtem.measurements, "AZIMUTHAL_STEP_SINGLE_PASS", single_pass)
    a, n = 8.0, 32
    cell = np.array([[a, 0.0], [-a / 2, a * 3**0.5 / 2]])
    b = np.linalg.inv(cell).T
    data = np.random.default_rng(3).random((2, n, n))
    sampling = tuple(np.linalg.norm(b, axis=1))
    energy = 200e3

    def average(metadata):
        patterns = DiffractionPatterns(
            data,
            sampling=sampling,
            fftshift=False,
            metadata={"energy": energy, **metadata},
            ensemble_axes_metadata=[OrdinalAxis(values=(0, 1))],
        ).copy_to_device(device)
        if lazy:
            patterns = patterns.ensure_lazy(chunks=(1, -1, -1))
        result = patterns.azimuthal_average(weighting_function=weighting_function)
        return asnumpy(result.compute().array), patterns.angular_sampling

    skewed, angular_sampling = average({"cell": cell})
    square, _ = average({})

    h = np.fft.fftfreq(n, 1 / n)
    k = h[:, None, None] * b[0] + h[None, :, None] * b[1]
    radius = np.linalg.norm(k, axis=-1) / min(sampling)
    expected = np.zeros_like(skewed)
    for i, center in enumerate(np.arange(skewed.shape[-1])):
        if weighting_function == "step":
            mask = np.abs(radius - center) < 0.5
        else:
            mask = np.exp(-((radius - center) ** 2) / 0.5)
        expected[..., i] = (data * mask).sum(axis=(-2, -1)) / mask.sum()

    np.testing.assert_allclose(skewed, expected, rtol=1e-6)
    assert not np.allclose(skewed, square, rtol=1e-2)


# ---------------------------------------------------------------------------
# Images — crop, complex accessors, abs, scan_noise, normalize_ensemble
# ---------------------------------------------------------------------------

def make_images(shape=(32, 32), sampling=(0.1, 0.1), value=None, complex_=False):
    """Build a bare ``Images`` object for tests that only need *some* image.

    ``value`` fills the array with a constant (as several noise/transform
    tests need); otherwise a reproducible random array is used, optionally
    complex-valued.
    """
    if value is not None:
        arr = np.full(shape, value, dtype=float)
    else:
        arr = np.random.default_rng(0).random(shape)
        if complex_:
            arr = arr + 1j * np.random.default_rng(1).random(shape)
    return Images(arr, sampling=sampling)


class TestImagesCrop:
    # Anisotropic shape and sampling, extent (3.2, 2.0) Å, so that x/y
    # mix-ups in the crop region change the result. Every crop below is an
    # exact whole number of pixels, so the expected region is unambiguous:
    # pixel i covers [i d, (i + 1) d).
    _shape, _sampling = (32, 40), (0.1, 0.05)

    def _images(self):
        return make_images(self._shape, self._sampling)

    def test_crop_reduces_extent(self):
        imgs = self._images()
        cropped = imgs.crop((1.5, 1.0))
        # 1.5 Å / 0.1 Å = 15 and 1.0 Å / 0.05 Å = 20 pixels from the origin.
        assert cropped.base_shape == (15, 20)
        assert np.allclose(cropped.extent, (1.5, 1.0))
        assert np.allclose(cropped.sampling, imgs.sampling)
        np.testing.assert_array_equal(cropped.array, imgs.array[:15, :20])

    def test_crop_centered(self):
        imgs = self._images()
        cropped = imgs.crop((1.2, 1.0), centered=True)
        # Centred: lower corner at extent/2 - crop/2 = (1.0, 0.5) Å, i.e.
        # pixel (10, 10); 12 x 20 pixels.
        assert cropped.base_shape == (12, 20)
        np.testing.assert_array_equal(cropped.array, imgs.array[10:22, 10:30])

    def test_crop_too_large_raises(self):
        imgs = make_images((32, 32), (0.1, 0.1))
        with pytest.raises(ValueError, match="smaller"):
            imgs.crop((999.0, 999.0))

    def test_crop_centered_with_offset_raises(self):
        imgs = make_images((32, 32), (0.1, 0.1))
        with pytest.raises(ValueError):
            imgs.crop((1.0, 1.0), offset=(0.1, 0.1), centered=True)

    def test_crop_with_offset(self):
        imgs = self._images()
        cropped = imgs.crop((1.5, 1.0), offset=(0.5, 0.3))
        # Lower corner (0.5, 0.3) Å = pixel (5, 6); 15 x 20 pixels.
        assert cropped.base_shape == (15, 20)
        np.testing.assert_array_equal(cropped.array, imgs.array[5:20, 6:26])


class TestImagesComplexAccessors:
    def test_real(self):
        imgs = make_images(complex_=True)
        real = imgs.real()
        assert not np.iscomplexobj(real.array)
        assert np.allclose(real.array, imgs.array.real)

    def test_imag(self):
        imgs = make_images(complex_=True)
        imag = imgs.imag()
        assert np.allclose(imag.array, imgs.array.imag)

    def test_phase(self):
        # Shifted so that the values cover all four quadrants.
        imgs = make_images(complex_=True) - (0.5 + 0.5j)
        phase = imgs.phase()
        assert not np.iscomplexobj(phase.array)
        np.testing.assert_allclose(phase.array, np.angle(imgs.array))

    def test_abs(self):
        imgs = make_images(complex_=True) - (0.5 + 0.5j)
        ab = imgs.abs()
        assert not np.iscomplexobj(ab.array)
        np.testing.assert_allclose(ab.array, np.abs(imgs.array))

    def test_real_on_real_raises(self):
        imgs = make_images(complex_=False)
        with pytest.raises(RuntimeError):
            imgs.real()


class TestImagesNormalizeEnsemble:
    # Two members, the second an affine transform (x -> 10 x + 5) of the first.
    _member = np.array([[1.0, 2.0], [3.0, 7.0]])
    _arr = np.stack([_member, 10 * _member + 5])

    def _images(self):
        return Images(
            self._arr,
            sampling=(0.1, 0.1),
            ensemble_axes_metadata=[OrdinalAxis(values=(0, 1))],
        )

    def test_normalize_reduces_spread(self):
        """Shifting by the min and scaling by the peak-to-peak range removes any
        per-member offset and scale: both members map onto the same image,
        spanning exactly [0, 1]."""
        normalized = self._images().normalize_ensemble(scale="ptp", shift="min")
        member = self._member
        # Per member (the whole 2-D image, not each row of it).
        expected = (member - member.min()) / (member.max() - member.min())
        np.testing.assert_allclose(normalized.array[0], expected)
        np.testing.assert_allclose(normalized.array[1], expected)

    def test_normalize_default_mean_max(self):
        """The defaults shift each member by its mean and divide by its max
        (evaluated before shifting): the members' means become zero."""
        normalized = self._images().normalize_ensemble()
        for original, result in zip(self._arr, normalized.array):
            np.testing.assert_allclose(
                result, (original - original.mean()) / original.max()
            )
            assert abs(result.mean()) < 1e-12

    @lazy_params
    @devices
    @pytest.mark.parametrize("scale, shift", [("max", "mean"), ("max", "min")])
    def test_matches_double_precision_oracle(self, scale, shift, lazy, device):
        """Each member of a (3, 5, 7) ensemble, chunked along both base axes when
        lazy, normalizes as its double-precision NumPy reduction says."""
        array = (np.random.default_rng(0).random((3, 5, 7)) + 0.5).astype(
            np.float32
        )
        images = Images(
            da.from_array(array, chunks=(1, 3, 4)) if lazy else array,
            sampling=0.1,
            ensemble_axes_metadata=[OrdinalAxis(values=(0, 1, 2))],
        ).copy_to_device(device)

        normalized = images.normalize_ensemble(scale=scale, shift=shift)

        assert normalized.is_lazy == lazy
        computed = normalized.compute().array
        assert_array_matches_device(computed, device)
        reference = array.astype(np.float64)
        expected = (
            reference - getattr(np, shift)(reference, axis=(1, 2), keepdims=True)
        ) / getattr(np, scale)(reference, axis=(1, 2), keepdims=True)
        np.testing.assert_allclose(
            asnumpy(computed), expected, rtol=0, atol=1e-6 * np.abs(expected).max()
        )

    def test_normalize_line_profiles_per_profile(self):
        """For 1-D members the reduction runs along the single base axis."""
        arr = np.array([[1.0, 3.0, 5.0], [2.0, 2.0, 8.0]])
        profiles = RealSpaceLineProfiles(
            arr, sampling=0.1, ensemble_axes_metadata=[OrdinalAxis(values=(0, 1))]
        )
        normalized = profiles.normalize_ensemble(scale="ptp", shift="min")
        np.testing.assert_allclose(normalized.array, [[0, 0.5, 1], [0, 0, 1]])

    @devices
    @pytest.mark.parametrize("scale, shift", [("ptp", "min"), ("max", "ptp")])
    def test_lazy_matches_eager(self, scale, shift, device):
        """A lazy measurement, chunked along both base axes, normalizes to the
        eager result for 'ptp' as scale and as shift."""
        array = (np.random.default_rng(0).random((3, 5, 7)) + 0.5).astype(get_dtype())
        axes = [OrdinalAxis(values=(0, 1, 2))]
        eager = Images(array, sampling=0.1, ensemble_axes_metadata=axes)
        eager = eager.copy_to_device(device)
        lazy = Images(
            da.from_array(array, chunks=(1, 3, 4)),
            sampling=0.1,
            ensemble_axes_metadata=axes,
        ).copy_to_device(device)
        expected = asnumpy(eager.normalize_ensemble(scale=scale, shift=shift).array)
        normalized = lazy.normalize_ensemble(scale=scale, shift=shift)
        assert normalized.is_lazy
        computed = normalized.array.compute()
        assert_array_matches_device(computed, device)
        np.testing.assert_allclose(
            asnumpy(computed),
            expected,
            rtol=0,
            atol=1e-6 * np.abs(expected).max(),
        )


class TestImagesRelativeDifference:
    def test_zero_difference(self):
        imgs = make_images()
        diff = imgs.relative_difference(imgs.copy())
        assert np.allclose(diff.array[np.isfinite(diff.array)], 0.0, atol=1e-10)

    def test_wrong_type_raises(self):
        imgs = make_images()
        dp = DiffractionPatterns(
            np.ones((8, 8)), sampling=0.1, metadata={"energy": 100e3}
        )
        with pytest.raises(RuntimeError):
            imgs.relative_difference(dp)


# ---------------------------------------------------------------------------
# DiffractionPatterns — integrate_radial, crop
# ---------------------------------------------------------------------------

def _dp(shape=(32, 32), fill=1.0):
    return DiffractionPatterns(
        np.full(shape, fill), sampling=0.05, metadata={"energy": 100e3}
    )


class TestDiffractionPatternsIntegrateRadial:
    def test_inner_equals_outer_zero_result(self):
        dp = _dp()
        result = dp.integrate_radial(inner=5, outer=5)
        assert np.all(result.array == 0.0)

    def test_larger_outer_gives_larger_sum(self):
        dp = _dp()
        r1 = dp.integrate_radial(0, 5)
        r2 = dp.integrate_radial(0, 10)
        assert r2.array.sum() >= r1.array.sum()


def _frequency_index_positions(n, fftshift):
    """Map integer spatial-frequency index -> array position, in numpy's
    fftfreq convention (shifted: zero frequency at n // 2)."""
    freqs = np.fft.fftfreq(n, 1 / n)
    if fftshift:
        freqs = np.fft.fftshift(freqs)
    return {int(round(f)): i for i, f in enumerate(freqs)}


class TestDiffractionPatternsCrop:
    @pytest.mark.parametrize("fftshift", [True, False])
    def test_crop_reduces_max_angle(self, fftshift):
        """Cropping to max_angle keeps exactly the frequencies |m| dα <= max_angle
        along each axis (an odd grid centred on zero frequency), with their
        original values and unchanged sampling."""
        shape, sampling, energy = (64, 48), (0.05, 0.08), 100e3
        arr = np.random.default_rng(3).random(shape)
        dp = DiffractionPatterns(
            arr, sampling=sampling, fftshift=fftshift, metadata={"energy": energy}
        )
        # Anisotropic sampling: the same angle is a different number of
        # frequency steps along x and y.
        angular_sampling = [d * energy2wavelength(energy) * 1e3 for d in sampling]
        max_angle = 10.2 * angular_sampling[0]  # 10 steps along x, 6 along y
        n_max = [int(np.round(max_angle / a)) for a in angular_sampling]
        assert n_max == [10, 6]

        cropped = dp.crop(max_angle=max_angle)

        assert cropped.shape == (2 * n_max[0] + 1, 2 * n_max[1] + 1)
        assert np.allclose(cropped.sampling, dp.sampling)
        assert cropped.fftshift == fftshift

        # Each kept frequency (m_x, m_y) must hold the original value at that
        # frequency.
        old = [_frequency_index_positions(n, fftshift) for n in shape]
        new = [_frequency_index_positions(n, fftshift) for n in cropped.shape]
        assert sorted(new[0]) == list(range(-n_max[0], n_max[0] + 1))
        assert sorted(new[1]) == list(range(-n_max[1], n_max[1] + 1))
        expected = np.zeros(cropped.shape)
        for mx, i in new[0].items():
            for my, j in new[1].items():
                expected[i, j] = arr[old[0][mx], old[1][my]]
        np.testing.assert_array_equal(cropped.array, expected)


class TestDiffractionPatternsIndexOrientations:
    """index_diffraction_spots with one orientation matrix per member indexes
    each member with its own matrix, eagerly and with any number of members
    per dask chunk: each member equals that member indexed on its own."""

    # 4 x 3 patterns, so no two ensemble axes have the same length
    SHAPE = (4, 3)
    ENERGIES = (60e3, 100e3, 200e3, 300e3)

    @staticmethod
    def _matrices(n, seed):
        from scipy.spatial.transform import Rotation

        return Rotation.random(n, random_state=seed).as_matrix()

    @staticmethod
    def _array():
        # float32 on every device (Metal stores float32), so the values compare
        # exactly: indexing without a radius only picks and masks pixels
        return np.random.default_rng(0).random(
            TestDiffractionPatternsIndexOrientations.SHAPE + (17, 21), np.float32
        )

    @staticmethod
    def _energy_axis_values(energy_axis):
        shape = TestDiffractionPatternsIndexOrientations.SHAPE
        energies = np.full(shape, 100e3)
        if energy_axis is not None:
            n = shape[energy_axis]
            values = TestDiffractionPatternsIndexOrientations.ENERGIES[:n]
            energies = np.take(values, np.indices(shape)[energy_axis])
        return energies

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def _members_alone(matrices_shape, energy_axis):
        """Each member indexed on its own, per index: (miller indices, array).
        It depends on the layout of the matrices and energies only, not on the
        chunking or the device."""
        cls = TestDiffractionPatternsIndexOrientations
        array = cls._array()
        matrices = cls._matrices(int(np.prod(matrices_shape)), seed=1).reshape(
            matrices_shape + (3, 3)
        )
        energies = cls._energy_axis_values(energy_axis)
        alone = {}
        for index in np.ndindex(cls.SHAPE):
            single = DiffractionPatterns(
                array[index], sampling=0.5, metadata={"energy": energies[index]}
            ).index_diffraction_spots(
                cell=4.0,
                orientation_matrices=matrices[
                    tuple(i if m > 1 else 0 for i, m in zip(index, matrices_shape))
                ],
            )
            alone[index] = ([tuple(h) for h in single.miller_indices], single.array)
        return alone

    @devices
    @pytest.mark.parametrize(
        "matrices_shape, energy_axis",
        [
            # varying on one axis, broadcast on the other
            ((4, 1), None),
            ((1, 3), None),
            # varying on both axes
            ((4, 3), None),
            # orientation and energy varying on the same axis, and on different axes
            ((4, 1), 0),
            ((4, 1), 1),
        ],
    )
    # eager; one member per chunk; every member in one chunk; uneven on both axes
    @pytest.mark.parametrize("chunks", [None, (1, 1), (4, 3), (3, 2)])
    def test_members_match_each_member_indexed_alone(
        self, device, matrices_shape, energy_axis, chunks
    ):
        matrices = self._matrices(int(np.prod(matrices_shape)), seed=1).reshape(
            matrices_shape + (3, 3)
        )
        axes = [OrdinalAxis(values=tuple(range(m))) for m in self.SHAPE]
        metadata = {"energy": 100e3}
        if energy_axis is not None:
            n = self.SHAPE[energy_axis]
            axes[energy_axis] = EnergyAxis(values=self.ENERGIES[:n])
            metadata = {}
        data = copy_to_device(self._array(), device)
        if chunks is not None:
            data = da.from_array(data, chunks=chunks + (-1, -1))
        patterns = DiffractionPatterns(
            data, sampling=0.5, metadata=metadata, ensemble_axes_metadata=axes
        )

        indexed = patterns.index_diffraction_spots(
            cell=4.0, orientation_matrices=matrices
        )
        assert indexed.is_lazy == (chunks is not None)
        values = asnumpy(indexed.compute().array)

        column = {tuple(h): j for j, h in enumerate(indexed.miller_indices)}
        alone = self._members_alone(matrices_shape, energy_axis)
        for index in np.ndindex(self.SHAPE):
            millers, expected = alone[index]
            columns = [column[h] for h in millers]
            others = np.setdiff1d(np.arange(len(column)), columns)
            np.testing.assert_array_equal(values[index][columns], expected)
            assert np.all(values[index][others] == 0)

    @lazy_params
    def test_more_matrices_than_patterns_raises(self, lazy):
        """One pattern cannot be indexed with three matrices: the result has
        one member per pattern."""
        patterns = DiffractionPatterns(
            np.random.default_rng(0).random((1, 17, 21)),
            sampling=0.5,
            metadata={"energy": 100e3},
            ensemble_axes_metadata=[OrdinalAxis(values=(0,))],
        )
        if lazy:
            patterns = patterns.lazy()
        with pytest.raises(ValueError, match="length 1 or the length"):
            patterns.index_diffraction_spots(
                cell=4.0, orientation_matrices=self._matrices(3, seed=1)
            )

    @staticmethod
    def _patterns(ensemble_shape, lazy):
        patterns = DiffractionPatterns(
            np.random.default_rng(0).random(ensemble_shape + (17, 21)),
            sampling=0.5,
            metadata={"energy": 100e3},
            ensemble_axes_metadata=[
                OrdinalAxis(values=tuple(range(n))) for n in ensemble_shape
            ],
        )
        return patterns.lazy() if lazy else patterns

    @lazy_params
    @pytest.mark.parametrize(
        "ensemble_shape, matrices_ensemble_shape, squeezed_shape",
        [
            # the shape of the patterns' ensemble: nothing to drop
            ((), (), ()),
            ((3,), (3,), (3,)),
            ((4, 3), (4, 3), (4, 3)),
            # one extra leading axis of length 1, and several
            ((), (1,), ()),
            ((), (1, 1), ()),
            ((3,), (1, 3), (3,)),
            ((3,), (1, 1, 3), (3,)),
            ((4, 3), (1, 4, 3), (4, 3)),
            # a length-1 axis within the ensemble axes is broadcast, not dropped
            ((4, 3), (4, 1), (4, 1)),
            ((4, 3), (1, 3), (1, 3)),
            # an extra leading axis of length 1 before a broadcast axis
            ((4, 3), (1, 4, 1), (4, 1)),
        ],
    )
    def test_extra_leading_axes_of_length_one_are_dropped(
        self, lazy, ensemble_shape, matrices_ensemble_shape, squeezed_shape
    ):
        """Matrices with extra leading axes of length 1 index the patterns as
        the matrices without them."""
        n = int(np.prod(matrices_ensemble_shape))
        matrices = self._matrices(n, seed=1).reshape(matrices_ensemble_shape + (3, 3))
        squeezed = matrices.reshape(squeezed_shape + (3, 3))

        indexed, expected = (
            self._patterns(ensemble_shape, lazy).index_diffraction_spots(
                cell=4.0, orientation_matrices=m
            )
            for m in (matrices, squeezed)
        )
        if lazy:
            indexed, expected = indexed.compute(), expected.compute()

        assert indexed.ensemble_shape == ensemble_shape
        assert indexed.array.shape == expected.array.shape
        assert indexed.array.shape[:-1] == ensemble_shape
        np.testing.assert_array_equal(indexed.array, expected.array)
        np.testing.assert_array_equal(indexed.miller_indices, expected.miller_indices)

    @lazy_params
    @pytest.mark.parametrize(
        "ensemble_shape, matrices_ensemble_shape",
        [
            # an extra leading axis longer than 1, alone and before a matching one
            ((), (2,)),
            ((3,), (2, 3)),
            ((4, 3), (2, 4, 3)),
            # the leading axis is the one that is compared with the ensemble
            # axis: a length-1 axis after it is not dropped in its place
            ((3,), (3, 1)),
            ((4, 3), (4, 1, 1)),
        ],
    )
    def test_extra_leading_axes_longer_than_one_raise(
        self, lazy, ensemble_shape, matrices_ensemble_shape
    ):
        """Only leading axes of length 1 beyond the ensemble axes are dropped."""
        matrices = self._matrices(int(np.prod(matrices_ensemble_shape)), seed=1)
        matrices = matrices.reshape(matrices_ensemble_shape + (3, 3))

        message = (
            "extra leading axes are not of length 1: the ensemble shape of the "
            f"matrices is {matrices_ensemble_shape}, that of the patterns is "
            f"{ensemble_shape}"
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            self._patterns(ensemble_shape, lazy).index_diffraction_spots(
                cell=4.0, orientation_matrices=matrices
            )


# ---------------------------------------------------------------------------
# RealSpaceLineProfiles
# ---------------------------------------------------------------------------

class TestRealSpaceLineProfiles:
    def test_sum_axis(self):
        arr = np.ones((4, 32))
        from abtem.core.axes import OrdinalAxis
        lp = RealSpaceLineProfiles(
            arr, sampling=0.1,
            ensemble_axes_metadata=[OrdinalAxis(values=tuple(range(4)))]
        )
        result = lp.sum(axis=0)
        assert result.base_shape == (32,)


# ---------------------------------------------------------------------------
# PolarMeasurements — integrate, integrate_radial
# ---------------------------------------------------------------------------

class TestPolarMeasurements:
    # Base shape (3 radial, 4 azimuthal). With the default geometry below, radial
    # bin i spans [5 i, 5 i + 5) mrad and azimuthal bin j spans
    # [j pi / 2, (j + 1) pi / 2) rad, i.e. the bins of
    # DiffractionPatterns.polar_binning(nbins_radial=3, nbins_azimuthal=4,
    # inner=0, outer=15). Limits select the bins whose centers lie in
    # [lower, upper), with the azimuth periodic in 2 pi.
    #
    # The non-uniform array is A[i, j] = 10 i + j, so
    #   row sums    R_i = sum_j A[i, j] = 40 i + 6        -> R = (6, 46, 86)
    #   column sums C_j = sum_i A[i, j] = 30 + 3 j        -> C = (30, 33, 36, 39)
    #   total       = 6 + 46 + 86 = 138
    # The second scan position holds 2 A, so every expected value doubles there.

    def _polar(
        self,
        values="indexed",
        radial_sampling=5.0,
        radial_offset=0.0,
        azimuthal_offset=0.0,
        lazy=False,
        device="cpu",
    ):
        i, j = np.meshgrid(np.arange(3), np.arange(4), indexing="ij")
        base = np.ones((3, 4)) if values == "ones" else 10.0 * i + j
        arr = np.stack([base, 2 * base])
        arr = copy_to_device(arr, device)
        if lazy:
            arr = da.from_array(arr, chunks=(1, -1, -1))
        return PolarMeasurements(
            arr,
            radial_sampling=radial_sampling,
            azimuthal_sampling=2 * np.pi / 4,
            radial_offset=radial_offset,
            azimuthal_offset=azimuthal_offset,
            ensemble_axes_metadata=[ScanAxis()],
            metadata={"energy": 100e3},
        )

    @staticmethod
    def _values(result):
        return np.asarray(result.compute().to_cpu().array)

    def test_construction(self):
        pm = self._polar()
        assert pm.shape[-2] == 3
        assert pm.shape[-1] == 4
        assert pm.outer_angle == 15.0

    # The bin selection is host NumPy on scalars; only the final sum runs on the
    # (lazy or device) array, so each table is a loop inside one test per
    # lazy/device pair.
    _integrate_cases = (
        # ones: every selected bin contributes 1.
        ("ones", None, None, 12.0),  # all 3 x 4 bins
        ("ones", (0, 10), None, 8.0),  # radial bins 0, 1 -> 2 x 4
        ("ones", None, (0, np.pi), 6.0),  # azimuthal bins 0, 1 -> 3 x 2
        ("ones", (0, 10), (0, np.pi), 4.0),  # 2 x 2
        # indexed: A[i, j] = 10 i + j.
        ("indexed", None, None, 138.0),  # total
        ("indexed", (0, 10), None, 52.0),  # R_0 + R_1 = 6 + 46
        ("indexed", (5, 15), None, 132.0),  # R_1 + R_2 = 46 + 86
        ("indexed", None, (0, np.pi), 63.0),  # C_0 + C_1 = 30 + 33
        ("indexed", None, (np.pi / 2, 2 * np.pi), 108.0),  # C_1 + C_2 + C_3
        # Limits inside a bin: centers are 2.5, 7.5, 12.5 mrad.
        ("indexed", (2, 12), None, 52.0),  # 2 <= 2.5, 7.5 < 12 -> R_0 + R_1
        ("indexed", (3, 12), None, 46.0),  # 2.5 < 3 -> R_1 only
        # Periodic azimuth: (-pi/2, pi/2) and (3pi/2, 5pi/2) are bins 3, 0.
        ("indexed", None, (-np.pi / 2, np.pi / 2), 69.0),  # C_3 + C_0
        ("indexed", None, (3 * np.pi / 2, 5 * np.pi / 2), 69.0),  # C_3 + C_0
        # Combined: i in {1, 2}, j = 1 -> A[1, 1] + A[2, 1] = 11 + 21.
        ("indexed", (5, 15), (np.pi / 2, np.pi), 32.0),
    )

    @lazy_params
    @pytest.mark.parametrize("device", ["cpu", gpu])
    def test_integrate_values(self, lazy, device):
        polar = {
            values: self._polar(values=values, lazy=lazy, device=device)
            for values in ("ones", "indexed")
        }
        for values, radial_limits, azimuthal_limits, expected in self._integrate_cases:
            result = polar[values].integrate(
                radial_limits=radial_limits, azimuthal_limits=azimuthal_limits
            )
            np.testing.assert_allclose(
                self._values(result),
                [expected, 2 * expected],
                err_msg=f"{values}, {radial_limits}, {azimuthal_limits}",
            )

    _offset_cases = (
        # radial_offset = 20: radial bin i spans [20 + 5 i, 25 + 5 i).
        ((25, 35), None, 132.0),  # R_1 + R_2
        ((0, 25), None, 6.0),  # nothing below the offset -> R_0 only
        # azimuthal_offset = pi/4: bin j spans [pi/4 + j pi/2, 3pi/4 + j pi/2).
        (None, (np.pi / 4, 5 * np.pi / 4), 63.0),  # C_0 + C_1
        (None, (3 * np.pi / 4, 7 * np.pi / 4), 69.0),  # C_1 + C_2
        # Bin 3 spans [7pi/4, 9pi/4), i.e. it wraps through 0.
        (None, (-np.pi / 4, np.pi / 4), 39.0),  # C_3
        # Combined: i = 0, j in {1, 2} -> A[0, 1] + A[0, 2] = 1 + 2.
        ((20, 25), (3 * np.pi / 4, 7 * np.pi / 4), 3.0),
    )

    @lazy_params
    @pytest.mark.parametrize("device", ["cpu", gpu])
    def test_integrate_values_with_offsets(self, lazy, device):
        pm = self._polar(
            radial_offset=20.0, azimuthal_offset=np.pi / 4, lazy=lazy, device=device
        )
        for radial_limits, azimuthal_limits, expected in self._offset_cases:
            result = pm.integrate(
                radial_limits=radial_limits, azimuthal_limits=azimuthal_limits
            )
            np.testing.assert_allclose(
                self._values(result),
                [expected, 2 * expected],
                err_msg=f"{radial_limits}, {azimuthal_limits}",
            )

    def test_integrate_limits_on_inexact_bin_edges(self):
        # With radial_sampling = 0.1 the edge 0.3 is bin index 3, although
        # 0.3 / 0.1 == 2.9999999999999996 in floating point. (0, 0.3) must select
        # all three radial bins: total = 138.
        pm = self._polar(radial_sampling=0.1)
        result = pm.integrate(radial_limits=(0, 0.3))
        np.testing.assert_allclose(self._values(result), [138.0, 276.0])

    def test_integrate_radial_limit_exceeded(self):
        # outer_angle is 15 mrad; a limit extending over a whole further bin
        # (center 17.5 mrad) asks for data that does not exist.
        with pytest.raises(RuntimeError):
            self._polar().integrate(radial_limits=(0, 20))

    def test_integrate_radial(self):
        # integrate_radial(5, 15) == integrate(radial_limits=(5, 15)) = R_1 + R_2.
        result = self._polar().integrate_radial(5, 15)
        np.testing.assert_allclose(self._values(result), [132.0, 264.0])

    def test_integrate_with_detector_regions(self):
        # Region k is flat index k of the (3, 4) base: region 1 = A[0, 1] = 1,
        # region 4 = A[1, 0] = 10.
        pm = self._polar()
        result = pm.integrate(detector_regions=[1, 4])
        np.testing.assert_allclose(self._values(result), [11.0, 22.0])


def test_lazy_filters_set_the_warning_filters_once(monkeypatch):
    # The CuPy branch of the FFT convolution imports cupyx.scipy.signal under
    # catch_warnings, which swaps the process-wide filter list; entered from
    # dask's threads at once, it can leave the import's filter installed or drop
    # the user's. Run that branch on NumPy blocks, with cupyx.scipy.signal
    # stood in by an empty module, and count the entries.
    import abtem.measurements as measurements

    names = ("cupyx", "cupyx.scipy", "cupyx.scipy.signal")
    modules = {name: types.ModuleType(name) for name in names}
    modules["cupyx"].scipy = modules["cupyx.scipy"]
    modules["cupyx.scipy"].signal = modules["cupyx.scipy.signal"]
    for name in names:
        monkeypatch.setitem(sys.modules, name, modules[name])
    monkeypatch.setattr(measurements, "cp", np)

    entries = []

    class CountingWarnings:
        def __getattr__(self, name):
            return getattr(warnings, name)

        def catch_warnings(self, *args, **kwargs):
            entries.append(None)
            return warnings.catch_warnings(*args, **kwargs)

    monkeypatch.setattr(measurements, "warnings", CountingWarnings())
    # monkeypatch restores the flag, so the stand-in is not recorded as the real
    # import
    monkeypatch.setattr(measurements, "_cupyx_signal_imported", False)

    images = Images(
        da.ones((16, 32, 32), chunks=(1, 32, 32)),
        sampling=0.1,
        ensemble_axes_metadata=[OrdinalAxis(values=tuple(range(16)))],
    )
    images.lorentzian_filter(0.3).compute(scheduler="threads", num_workers=4)

    assert len(entries) == 1


def test_diffraction_patterns_interpolate_line_skew_cell_uses_reciprocal_metric():
    """interpolate_line's skew-cell handling must use the *reciprocal* lattice for a
    reciprocal-space measurement (e.g. DiffractionPatterns), not the real-space cell
    carried in metadata['cell'] -- using the real-space cell directly would apply an
    Angstrom-scale transform to 1/Angstrom-scale positions."""
    import abtem

    a, cz = 3.0, 2.0
    cell = np.array(
        [[a, 0, 0], [a * np.cos(np.deg2rad(60)), a * np.sin(np.deg2rad(60)), 0], [0, 0, cz]]
    )
    atoms = ase.Atoms("C", cell=cell, pbc=True, positions=[(0, 0, 0)])
    dp = (
        abtem.PlaneWave(energy=100e3)
        .multislice(abtem.Potential(atoms, gpts=(120, 120), slice_thickness=cz))
        .compute()
        .diffraction_patterns(max_angle="full", fftshift=True)
    )
    assert "cell" in dp.metadata

    cell2d = cell[:2, :2]
    reciprocal_cell = np.linalg.inv(cell2d).T  # rows are the reciprocal lattice vectors
    b1 = reciprocal_cell[0]

    # A fractional (1, 0) line must land on the true reciprocal lattice vector b1, and
    # match interpolating the same Cartesian point directly.
    frac_profile = dp.interpolate_line(
        start=(0.0, 0.0), end=(1.0, 0.0), gpts=30, endpoint=True, fractional=True
    )
    cartesian_profile = dp.interpolate_line(
        start=(0.0, 0.0), end=tuple(b1), gpts=30, endpoint=True
    )
    np.testing.assert_allclose(frac_profile.array, cartesian_profile.array)
    np.testing.assert_allclose(frac_profile.metadata["end"], b1)


@devices
@pytest.mark.parametrize(
    "method",
    ["gaussian_filter", "lorentzian_filter", "source_size", "lorentzian_source_size"],
)
def test_filters_do_nothing_along_an_axis_sampled_at_zero(method, device):
    # the axis of a scan whose positions coincide (a zero-extent GridScan axis)
    # has sampling 0, so the widths in pixels divided by zero
    rng = np.random.default_rng(3)
    array = rng.random((5, 12)).astype(get_dtype(complex=False))
    if method in ("gaussian_filter", "lorentzian_filter"):
        def make(sampling):
            return Images(array, sampling=sampling).copy_to_device(device)

        apply = getattr(Images, method)
    else:
        def make(sampling):
            axes = [ScanAxis(sampling=d, _main=True) for d in sampling]
            ones = np.ones((1, 1, 4, 4), get_dtype(complex=False))
            return DiffractionPatterns(
                array[:, :, None, None] * ones,
                sampling=0.1,
                ensemble_axes_metadata=axes,
                metadata={"energy": 100e3},
            ).copy_to_device(device)

        name = "gaussian_source_size" if method == "source_size" else method
        apply = getattr(DiffractionPatterns, name)

    result = apply(make((0.0, 0.1)), 0.3).compute()
    # equal to no width along that axis. Margin: the two routes run the same
    # kernel, so on CPU they agree exactly (measured worst difference 0.0) and
    # atol=1e-6 only leaves room for accelerator rounding; a width that is
    # applied along the zero-sampled axis moves the result by >= 1e-3 (Gaussian)
    # to 7e-2 (Lorentzian), 3 to 5 orders more.
    expected = apply(make((1.0, 0.1)), (0.0, 0.3)).compute()
    np.testing.assert_allclose(
        asnumpy(result.array), asnumpy(expected.array), rtol=0, atol=1e-6
    )


def test_show_overlays_the_rows_of_an_ensemble_without_base_axes():
    # An ensemble is plotted along its last axis. The line labels came from every
    # axis, including that one, so there were more labels than lines, which
    # matplotlib refuses (matplotlib before 3.11 took the whole list as the label).
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from abtem.core.axes import ThicknessAxis
    from abtem.measurements import MeasurementsEnsemble

    array = np.random.default_rng(0).random((2, 40)).astype(np.float32)
    measurements = MeasurementsEnsemble(
        array,
        ensemble_axes_metadata=[
            OrdinalAxis(label="channel", values=("single", "double")),
            ThicknessAxis(label="z", units="Å", values=tuple(np.linspace(1, 40, 40))),
        ],
    )

    try:
        measurements.show(overlay=True, legend=True)
        lines = plt.gcf().axes[0].get_lines()
    finally:
        plt.close("all")

    assert [line.get_label() for line in lines] == ["channel = single", "channel = double"]
    for line, row in zip(lines, array):
        np.testing.assert_allclose(line.get_ydata(), row)


def test_miller_index_labels_have_only_the_attributes_of_an_annotation():
    """The labels pass `Annotation` methods on to each label and have no others.

    Plotting runs on the CPU whatever the device of the measurement, so no device is
    parametrised.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ase.build import bulk

    patterns = DiffractionPatterns(
        np.random.default_rng(0).random((48, 40)),
        sampling=(0.2, 0.25),
        metadata={"energy": 100e3},
        fftshift=True,
    )
    indexed = patterns.index_diffraction_spots(cell=bulk("Si", cubic=True).cell)
    try:
        labels = indexed.show(annotations=True).artists[0, 0].annotations
        assert not hasattr(labels, "no_such_attribute")
        assert getattr(labels, "_no_such_attribute", None) is None
        with pytest.raises(AttributeError):
            labels.stale  # a non-callable attribute of Annotation is not delegated
        assert len(copy.deepcopy(labels)._annotations) == len(labels._annotations)

        labels.set_fontsize(12)
        assert {label.get_fontsize() for label in labels._annotations} == {12.0}
    finally:
        plt.close("all")


@pytest.mark.parametrize("cls", [DiffractionPatterns, Images])
@pytest.mark.parametrize(
    "special, limits",
    [
        (np.nan, dict()),
        (np.nan, dict(vmin=0.1, vmax=1.2)),
        (np.nan, dict(logscale=True)),
        (np.inf, dict()),
        (np.inf, dict(logscale=True)),
        (0.0, dict(logscale=True)),
    ],
)
def test_show_complex_measurements_with_masked_pixels(cls, special, limits):
    """A pixel the amplitude norm masks (NaN, inf, zero on a log scale) is
    transparent and the other pixels are drawn as without it, when shown, after a
    power change (which replaces a log norm by a power norm) and when the
    visualization moves to another member. Host matplotlib code, so the device is
    not a parameter."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    shape = (2, 20, 27)
    array = (rng.random(shape) + 1j * rng.random(shape)).astype(np.complex64)
    finite = array.copy()
    # a value inside the range of the others, which gives the same limits
    finite[:, 2, 5] = array[:, 3, 3]
    array[:, 2, 5] = special
    kwargs = dict(sampling=0.1, ensemble_axes_metadata=[OrdinalAxis(values=(0, 1))])
    if cls is DiffractionPatterns:
        kwargs.update(fftshift=True, metadata={"energy": 100e3})

    def alpha(artist):
        return np.ma.filled(np.ma.asarray(artist.phase_axes_image.get_alpha()), -1.0)

    def alphas(data):
        visualization = cls(data, **kwargs).show(**limits)
        artist = visualization.artists[0, 0]
        found = [alpha(artist)]
        artist.set_power(0.5)
        found.append(alpha(artist))
        visualization.update_data_indices((1,))
        found.append(alpha(artist))
        return found

    try:
        expected, found = alphas(finite), alphas(array)
    finally:
        plt.close("all")

    # the image is drawn transposed
    keep = np.ones(expected[0].shape, dtype=bool)
    keep[5, 2] = False
    for e, f in zip(expected, found):
        assert f[5, 2] == 0.0
        np.testing.assert_array_equal(f[keep], e[keep])


def test_show_labels_the_real_and_imaginary_lines_of_an_overlaid_ensemble():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from abtem.core.axes import ThicknessAxis
    from abtem.measurements import MeasurementsEnsemble

    rng = np.random.default_rng(1)
    array = (rng.random((2, 40)) + 1j * rng.random((2, 40))).astype(np.complex64)
    measurements = MeasurementsEnsemble(
        array,
        ensemble_axes_metadata=[
            OrdinalAxis(label="channel", values=("single", "double")),
            ThicknessAxis(label="z", units="Å", values=tuple(np.linspace(1, 40, 40))),
        ],
    )

    try:
        measurements.show(overlay=True, legend=True)
        lines = plt.gcf().axes[0].get_lines()
    finally:
        plt.close("all")

    assert [line.get_label() for line in lines] == [
        "channel = single(real)",
        "channel = double(real)",
        "channel = single(imag)",
        "channel = double(imag)",
    ]
    np.testing.assert_allclose(lines[0].get_ydata(), array[0].real)
    np.testing.assert_allclose(lines[3].get_ydata(), array[1].imag)


def test_poisson_noise_needs_exactly_one_dose():
    # with neither, the dose was NaN and NumPy failed with "lam value too large"
    images = Images(np.ones((4, 4)), sampling=0.1)

    with pytest.raises(RuntimeError, match="Provide one of"):
        images.poisson_noise()
    with pytest.raises(RuntimeError, match="Provide one of"):
        images.poisson_noise(dose_per_area=1.0, total_dose=1.0)

    assert images.poisson_noise(total_dose=1e3, seed=0).shape == images.shape


def _indexed_patterns():
    return IndexedDiffractionPatterns(
        np.array([1.0, 2.0, 4.0]),
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        np.eye(3) * 0.2,
    )


@pytest.mark.parametrize(
    "spot, expected", [(None, [0.25, 0.5, 1.0]), ((1, 0, 0), [0.5, 1, 2])]
)
def test_indexed_patterns_normalize_to_a_spot_and_keep_their_lattice(spot, expected):
    # the reciprocal lattice vectors were replaced by the spot positions
    patterns = _indexed_patterns()

    normalized = patterns.normalize_to_spot(spot)

    np.testing.assert_allclose(normalized.array, expected)
    np.testing.assert_array_equal(normalized.miller_indices, patterns.miller_indices)
    np.testing.assert_array_equal(
        normalized.reciprocal_lattice_vectors, patterns.reciprocal_lattice_vectors
    )
    np.testing.assert_allclose(normalized.positions, patterns.positions)


def test_indexed_patterns_cannot_infer_a_pixel_area():
    # a missing @property made this a TypeError (method * float)
    with pytest.raises(RuntimeError, match="Cannot infer pixel area"):
        _indexed_patterns().poisson_noise(dose_per_area=1.0)


_COUNT_DTYPES = [np.int32, np.uint16, np.float32, np.float64]


def _count_patterns(dtype, lazy, device="cpu"):
    counts = (np.random.default_rng(3).random((3, 4, 16, 16)) * 200).astype(dtype)
    try:
        on_device = copy_to_device(counts, device)
    except RuntimeError as error:
        # the torch backend holds no 8 or 16 bit integers
        if "is not supported on Metal" not in str(error):
            raise
        pytest.skip(str(error))
    if on_device.dtype != counts.dtype:
        pytest.skip(f"{device} holds {counts.dtype} counts as {on_device.dtype}")
    counts = on_device
    return DiffractionPatterns(
        da.from_array(counts, chunks=(2, 2, 16, 16)) if lazy else counts,
        sampling=0.1,
        ensemble_axes_metadata=[ScanAxis(sampling=0.2, _main=True)] * 2,
        metadata={"energy": 100e3},
    )


_RADIAL_OPERATIONS = {
    "integrate_radial": lambda m: m.integrate_radial(0, 10),
    "integrate_radial_weighted": lambda m: m.integrate_radial(
        0, 10, sensitivity=lambda r: 1.0 + 0.0 * r
    ),
    "azimuthal_average": lambda m: m.azimuthal_average(),
    "azimuthal_average_gaussian": lambda m: m.azimuthal_average(
        weighting_function="gaussian"
    ),
    "polar_binning": lambda m: m.polar_binning(2, 4, inner=0, outer=10),
    "polar_binning_weighted": lambda m: m.polar_binning(
        2, 4, inner=0, outer=10, sensitivity=lambda r: 1.0 + 0.0 * r
    ),
}


@devices
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("dtype", _COUNT_DTYPES)
@pytest.mark.parametrize("operation", _RADIAL_OPERATIONS)
def test_radial_integrals_and_averages_declare_the_dtype_they_compute(
    operation, dtype, precision, device
):
    """Integer counts used to be declared as their own dtype by a lazy
    `integrate_radial` (it computes int64) and `azimuthal_average` (float64, whatever
    the precision, and truncated to integers by the Gaussian weighting)."""
    with abtem.config.set({"precision": precision}):
        run = _RADIAL_OPERATIONS[operation]
        eager = run(_count_patterns(dtype, lazy=False, device=device))
        lazy = run(_count_patterns(dtype, lazy=True, device=device))
        computed = lazy.compute().array

    assert lazy.array.dtype == computed.dtype == eager.array.dtype
    if not np.issubdtype(dtype, np.inexact):
        if operation == "integrate_radial":
            assert computed.dtype == np.int64  # integer counts sum exactly
        else:
            assert computed.dtype == np.dtype(precision)
    else:
        assert computed.dtype == np.dtype(dtype)  # floating point counts keep theirs
    np.testing.assert_allclose(asnumpy(computed), asnumpy(eager.array), rtol=1e-5)


@devices
@pytest.mark.parametrize("weighting_function", ["step", "gaussian"])
def test_azimuthal_average_of_integer_counts_is_not_truncated(
    weighting_function, device
):
    # the double precision reference stays on the host: a single precision backend
    # has no float64
    host = _count_patterns(np.int32, lazy=False)
    counts = _count_patterns(np.int32, lazy=False, device=device)
    exact = DiffractionPatterns(
        host.array.astype(np.float64),
        sampling=host.sampling,
        ensemble_axes_metadata=host.ensemble_axes_metadata,
        metadata=host.metadata,
    )

    averaged = counts.azimuthal_average(weighting_function=weighting_function).array
    expected = exact.azimuthal_average(weighting_function=weighting_function).array

    averaged, expected = asnumpy(averaged), asnumpy(expected)
    assert not np.array_equal(averaged, np.round(averaged))  # fractional averages
    np.testing.assert_allclose(averaged, expected, rtol=1e-5)


@devices
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize(
    "dtype, value",
    [
        (np.uint8, 127),
        (np.int16, 16383),
        (np.uint16, 32767),
        (np.int32, 2**30),  # the integer type of the torch backend
    ],
)
def test_azimuthal_average_of_small_integer_counts_does_not_overflow(
    dtype, value, lazy, device
):
    # The step bins were summed in the type of the counts, which wraps around: a
    # uniform pattern averaged to a different value in every bin.
    patterns = DiffractionPatterns(
        np.full((1, 64, 64), value, dtype=dtype),
        sampling=(0.05, 0.05),
        fftshift=True,
        metadata={"energy": 200e3},
        ensemble_axes_metadata=[OrdinalAxis(values=(0,))],
    )
    try:
        patterns = patterns.copy_to_device(device)
    except RuntimeError as error:
        # the torch backend holds no 8 or 16 bit integers
        if "is not supported on Metal" not in str(error):
            raise
        pytest.skip(str(error))
    if lazy:
        patterns = patterns.ensure_lazy(chunks=(1, -1, -1))

    averaged = patterns.azimuthal_average().compute()

    assert_array_matches_device(averaged.array, device)
    assert averaged.array.dtype == np.dtype(get_dtype())
    values = asnumpy(averaged.array)
    occupied = values != 0  # a bin with no pixel is zero
    assert occupied.sum() > 5
    np.testing.assert_allclose(values[occupied], value, rtol=1e-6)


@devices
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize(
    "sensitivity", [None, lambda r: 1.0 + 0.0 * r], ids=["unweighted", "weighted"]
)
@pytest.mark.parametrize(
    "dtype, value",
    [
        (np.uint8, 200),
        (np.int16, 16383),
        (np.uint16, 60000),
        (np.int32, 2**30),  # the integer type of the torch backend
    ],
)
def test_polar_binning_of_integer_counts_does_not_overflow(
    dtype, value, sensitivity, lazy, device
):
    # The bins were summed in the type of the counts, which wraps around; the
    # exact int64 sum of integrate_radial over the same pixels is the reference.
    patterns = DiffractionPatterns(
        np.full((1, 64, 64), value, dtype=dtype),
        sampling=(0.05, 0.05),
        metadata={"energy": 100e3},
        ensemble_axes_metadata=[OrdinalAxis(values=(0,))],
    )
    expected = asnumpy(patterns.integrate_radial(0, 40).array)
    try:
        patterns = patterns.copy_to_device(device)
    except RuntimeError as error:
        # the torch backend holds no 8 or 16 bit integers
        if "is not supported on Metal" not in str(error):
            raise
        pytest.skip(str(error))
    if lazy:
        patterns = patterns.ensure_lazy(chunks=(1, -1, -1))

    binned = patterns.polar_binning(
        1, 1, inner=0, outer=40, sensitivity=sensitivity
    ).compute()

    assert_array_matches_device(binned.array, device)
    assert binned.array.dtype == np.dtype(get_dtype())
    assert expected[0] > np.iinfo(dtype).max  # the sum overflows the counts' type
    np.testing.assert_allclose(asnumpy(binned.array)[:, 0, 0], expected, rtol=1e-6)


@pytest.mark.parametrize(
    "shape, kwargs, num_panels, num_points",
    [
        ((3,), {}, (1, 1), 3),
        ((3, 4), {}, (1, 1), 4),
        ((3, 4), {"explode": (0,)}, (3, 1), 4),
        ((3, 4, 2), {}, (1, 1), 2),
    ],
)
def test_show_of_a_measurement_ensemble_plots_along_its_last_free_axis(
    shape, kwargs, num_panels, num_points
):
    # without base axes, show() found no axis to plot along and raised IndexError
    import matplotlib.pyplot as plt

    from abtem.core.axes import OrdinalAxis
    from abtem.measurements import MeasurementsEnsemble

    axes = [
        OrdinalAxis(values=tuple(range(n)), label=f"a{i}") for i, n in enumerate(shape)
    ]
    ensemble = MeasurementsEnsemble(
        np.random.default_rng(0).random(shape), ensemble_axes_metadata=axes
    )

    visualization = ensemble.show(**kwargs)
    try:
        assert visualization.axes.shape == num_panels
        assert len(visualization.axes[0, 0].lines[0].get_xdata()) == num_points
    finally:
        plt.close("all")


def test_show_of_a_measurement_ensemble_with_every_axis_exploded_explains_itself():
    from abtem.core.axes import OrdinalAxis
    from abtem.measurements import MeasurementsEnsemble

    ensemble = MeasurementsEnsemble(
        np.zeros(3), ensemble_axes_metadata=[OrdinalAxis(values=(0, 1, 2))]
    )
    with pytest.raises(ValueError, match="none is left to plot along"):
        ensemble.show(explode=True)


@pytest.mark.parametrize("logscale", [True, False])
def test_line_profiles_show_with_a_logscale_keyword(logscale):
    # the keyword reached matplotlib's Line2D, which does not know it
    import matplotlib.pyplot as plt

    from abtem.core.axes import LinearAxis

    profiles = RealSpaceLineProfiles(
        np.array([1.0, 10.0, 100.0, 1000.0]),
        sampling=0.1,
        metadata={},
    )
    visualization = profiles.show(logscale=logscale)
    try:
        assert visualization.axes[0, 0].get_yscale() == ("log" if logscale else "linear")
    finally:
        plt.close("all")


@pytest.mark.parametrize(
    "y",
    [
        np.linspace(100, 1000, 50),
        np.linspace(10, 1000, 50),
        np.logspace(-3, 0, 50),
        np.linspace(-1, 1, 50),
        np.full(50, 3.0),
    ],
    ids=["100-1000", "10-1000", "decades", "with negatives", "constant"],
)
def test_log_scale_line_profiles_have_one_margin_rule(y):
    # two rules set the limits, with a lower margin of a factor 1.82 for 100 to 1000
    # and 1.1 for 10 to 1000; the margin is now the same factor at both ends
    import matplotlib.pyplot as plt

    visualization = RealSpaceLineProfiles(y, sampling=0.1).show(logscale=True)
    try:
        low, high = visualization.axes[0, 0].get_ylim()
        shown = y[y > 0]
        assert low < shown.min() and high > shown.max()
        np.testing.assert_allclose(shown.min() / low, high / shown.max(), rtol=1e-6)
        assert shown.min() / low < 1.5 or shown.max() == shown.min()
        # the artist reports the same limits as it sets
        np.testing.assert_allclose(
            visualization.artists[0, 0].get_ylim(), [low, high], rtol=1e-6
        )
    finally:
        plt.close("all")


@pytest.mark.parametrize("y", [np.zeros(5), -np.ones(5)], ids=["zeros", "negative"])
def test_log_scale_line_profiles_without_a_positive_value_warn(y):
    import matplotlib.pyplot as plt

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            RealSpaceLineProfiles(y, sampling=0.1).show(logscale=True)
        messages = [str(w.message) for w in caught]
        # abTEM's own message; matplotlib's "Data has no positive values" comes for
        # these data whatever abTEM does
        assert any("to show on a logarithmic axis" in m for m in messages), messages
    finally:
        plt.close("all")


def _exploded_log_profiles(members):
    return RealSpaceLineProfiles(
        np.array(members, dtype=float),
        sampling=0.1,
        ensemble_axes_metadata=[
            OrdinalAxis(label="member", values=tuple(range(len(members))))
        ],
        metadata={},
    )


@pytest.mark.parametrize(
    "members",
    [
        [np.append(np.linspace(1, 10, 9), 0.0), np.linspace(100, 1000, 10)],
        [np.linspace(1, 10, 10), np.linspace(100, 1000, 10), np.zeros(10)],
    ],
    ids=["one_zero", "all_zero_member"],
)
def test_common_log_limits_of_exploded_profiles_cover_every_panel(members):
    # each panel took the limits of its own smallest positive value, and the shared
    # axis kept those of the last: the first member was drawn outside its axis
    import matplotlib.pyplot as plt

    visualization = _exploded_log_profiles(members).show(
        explode=True, logscale=True, common_scale=True
    )
    try:
        # the extremes of the positive values of all the members, with one margin
        margin = (1000 / 1) ** 0.05
        for i in np.ndindex(visualization.axes.shape):
            np.testing.assert_allclose(
                visualization.axes[i].get_ylim(), [1 / margin, 1000 * margin]
            )
    finally:
        plt.close("all")


def test_common_log_limits_of_complex_profiles_cover_the_real_and_imaginary_lines():
    # the limits came from the real part of the array, with a ComplexWarning, and the
    # imaginary line of the first member was drawn outside its panel
    import matplotlib.pyplot as plt

    x = np.linspace(1, 10, 10)
    profiles = RealSpaceLineProfiles(
        np.array([x + 1000j * x, 2 * x + 1j * x]),
        sampling=0.1,
        ensemble_axes_metadata=[OrdinalAxis(label="m", values=(0, 1))],
        metadata={},
    )
    visualization = profiles.show(explode=True, logscale=True, common_scale=True)
    try:
        # the lines drawn span 1 to 10000, with one margin
        margin = (10000 / 1) ** 0.05
        for i in np.ndindex(visualization.axes.shape):
            np.testing.assert_allclose(
                visualization.axes[i].get_ylim(), [1 / margin, 10000 * margin]
            )
    finally:
        plt.close("all")


@devices
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("binning", ["polar_binning", "radial_binning"])
@pytest.mark.parametrize(
    "dtype, value",
    [
        (np.uint8, 200),
        (np.uint16, 60000),
        (np.int16, 30000),
        (np.int32, 2**30),
    ],
)
def test_binning_of_integer_counts_does_not_overflow(
    dtype, value, binning, lazy, device
):
    # The bin sums were accumulated in the type of the counts, which wraps around
    # (uint8, uint16) without a warning, eagerly and lazily alike; 1.0.12 summed in
    # the configured precision.
    patterns = DiffractionPatterns(
        np.full((1, 64, 64), value, dtype=dtype),
        sampling=(0.05, 0.05),
        fftshift=True,
        metadata={"energy": 100e3},
        ensemble_axes_metadata=[OrdinalAxis(values=(0,))],
    )
    try:
        patterns = patterns.copy_to_device(device)
    except RuntimeError as error:
        # the torch backend holds no 8 or 16 bit integers
        if "is not supported on Metal" not in str(error):
            raise
        pytest.skip(str(error))
    if lazy:
        patterns = patterns.ensure_lazy(chunks=(1, -1, -1))

    if binning == "polar_binning":
        binned = getattr(patterns, binning)(1, 1, inner=0, outer=40)
    else:
        binned = getattr(patterns, binning)(1, inner=0, outer=40)
    binned = binned.compute()

    assert_array_matches_device(binned.array, device)
    assert binned.array.dtype == np.dtype(get_dtype())
    # every pixel inside the outer angle counts once, whatever the dtype
    n_pixels = asnumpy(patterns.integrate_radial(0, 40).compute().array)[0] / value
    assert n_pixels * value > np.iinfo(dtype).max  # the sum overflows the counts' type
    np.testing.assert_allclose(asnumpy(binned.array).sum(), n_pixels * value, rtol=1e-5)


@requires_gpu
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_azimuthal_average_of_patterns_detected_on_a_gpu_but_held_on_the_host(lazy):
    # `apply_transform` labels every output of a GPU source with the GPU, also when
    # the detector's `to_cpu` has moved the array to NumPy; the step bins were then
    # built on the GPU and met the host pattern, which CuPy refuses to convert.
    values = np.random.default_rng(7).random((2, 32, 32)).astype(np.float32)

    def patterns():
        dp = DiffractionPatterns(
            values.copy(),
            sampling=(0.1, 0.1),
            fftshift=True,
            metadata={"energy": 100e3},
            ensemble_axes_metadata=[OrdinalAxis(values=(0, 1))],
        )
        return dp.ensure_lazy(chunks=(1, -1, -1)) if lazy else dp

    expected = patterns().azimuthal_average().compute()

    labelled = patterns()
    labelled._device = "gpu"
    assert isinstance(labelled.array, (np.ndarray, da.Array))
    actual = labelled.azimuthal_average().compute()

    np.testing.assert_allclose(actual.array, expected.array, rtol=1e-6)
