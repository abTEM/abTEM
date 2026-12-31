import os
import re
import zipfile
from numbers import Number

import ase
import hypothesis.extra.numpy as numpy_st
import numpy as np
import hypothesis.strategies as st
import pytest
import strategies as abtem_st
from hypothesis import given, settings
# from abtem.core.test.strategies import random_chunks, random_array_object
from utils import (assert_array_matches_device, assert_array_matches_laziness,
                   assert_array_objects_equal, devices, gpu, lazy_params,
                   remove_dummy_dimensions, si_cubic_atoms)

import abtem
import abtem.array
from abtem.array import concatenate  # , concat_array_object_ensemble_blocks
from abtem.array import stack
from abtem.core.axes import (
    EnergyAxis,
    LinearAxis,
    NonLinearAxis,
    OrdinalAxis,
    RealSpaceAxis,
    ReciprocalSpaceAxis,
    ScanAxis,
    TiltAxis,
)
from abtem.core.energy import EnergyUndefinedError
from abtem.core.backend import asnumpy, copy_to_device, get_array_module
from abtem.measurements import DiffractionPatterns, Images

# The full set of `has_array` strategies exercised by most array-object tests.
ALL_HAS_ARRAY = [
    abtem_st.images,
    abtem_st.diffraction_patterns,
    abtem_st.line_profiles,
    abtem_st.polar_measurements,
    abtem_st.waves,
    abtem_st.potential_array,
    abtem_st.s_matrix_array,
]

# The subset used by tests that don't support potential arrays or S-matrix
# arrays (e.g. from_array_and_metadata, concatenation).
HAS_ARRAY_NO_POTENTIAL = [
    abtem_st.images,
    abtem_st.diffraction_patterns,
    abtem_st.line_profiles,
    abtem_st.polar_measurements,
    abtem_st.waves,
]


@given(data=st.data())
@lazy_params
@devices
@pytest.mark.parametrize("has_array", HAS_ARRAY_NO_POTENTIAL + [abtem_st.s_matrix_array])
def test_indexing(data, has_array, lazy, device):
    """Only ensemble axes can be indexed: an index over the base axes raises.

    The index is drawn over the whole shape, so it covers both cases; an index one
    longer than the ensemble shape is also checked on every draw, so the raise is
    asserted even when the draw stays within the ensemble axes. PotentialArray
    indexes its slices as well and has its own test below."""
    has_array = data.draw(has_array(lazy=lazy, device=device))
    ensemble_ndim = len(has_array.ensemble_shape)

    with pytest.raises(RuntimeError, match="too many indices"):
        has_array[(0,) * (ensemble_ndim + 1)]

    indices = data.draw(
        numpy_st.basic_indices(
            has_array.shape, allow_newaxis=False, allow_ellipsis=False
        )
    )

    if isinstance(indices, Number):
        num_indices, num_lost_axes = 1, 1
    elif isinstance(indices, slice):
        num_indices, num_lost_axes = 1, 0
    else:
        num_indices = len(indices)
        num_lost_axes = sum(1 for i in indices if isinstance(i, Number))

    if num_indices > ensemble_ndim:
        with pytest.raises(RuntimeError, match="too many indices"):
            has_array[indices]
    else:
        assert len(has_array[indices].shape) == len(has_array.shape) - num_lost_axes


@given(data=st.data())
@lazy_params
@devices
@pytest.mark.parametrize("has_array", [abtem_st.potential_array])
def test_indexing_potential(data, has_array, lazy, device):
    has_array = data.draw(has_array(lazy=lazy, device=device))
    indices = data.draw(
        numpy_st.basic_indices(
            has_array.shape[:-2], allow_newaxis=False, allow_ellipsis=False
        )
    )

    if isinstance(indices, Number):
        num_lost_axes = 1
    elif isinstance(indices, slice):
        num_lost_axes = 0
    else:
        ensemble_indices = indices[: len(has_array.shape) - 3]
        num_lost_axes = sum(1 for i in ensemble_indices if isinstance(i, Number))

    assert len(has_array[indices].shape) == max(len(has_array.shape) - num_lost_axes, 3)


@given(data=st.data())
@lazy_params
@devices
@pytest.mark.parametrize("has_array", ALL_HAS_ARRAY)
def test_shape_bookkeeping(data, has_array, lazy, device):
    """The shape is the ensemble shape followed by the base shape, with one axis
    metadata each, and expand_dims, squeeze and ensure_lazy keep that."""
    has_array = data.draw(has_array(lazy=lazy, device=device))
    assert len(has_array.base_shape) == has_array._base_dims
    assert has_array.shape == has_array.ensemble_shape + has_array.base_shape
    assert len(has_array.base_axes_metadata) == len(has_array.base_shape)
    assert len(has_array.ensemble_axes_metadata) == len(has_array.ensemble_shape)

    expanded = has_array.expand_dims((0,))
    assert expanded.shape == (1,) + has_array.shape
    expanded = expanded.expand_dims((1,))
    assert expanded.shape == (1, 1) + has_array.shape

    squeezed = has_array.squeeze()
    assert (
        remove_dummy_dimensions(has_array.ensemble_shape) + has_array.base_shape
        == squeezed.shape
    )

    made_lazy = has_array.ensure_lazy()
    assert made_lazy.is_lazy
    assert_array_matches_laziness(made_lazy.array, True)


@settings(max_examples=5)
@given(
    data=st.data(),
    # A directory store or, for a .zip suffix, a Zarr 3 zip store.
    url=st.one_of(
        abtem_st.temporary_path(allow_none=False),
        abtem_st.temporary_path_zip(allow_none=False),
    ),
)
@lazy_params
@devices
@pytest.mark.parametrize("has_array", ALL_HAS_ARRAY)
def test_to_zarr_from_zarr(data, has_array, url, lazy, device):
    has_array = data.draw(has_array(lazy=lazy, device=device))
    has_array.to_zarr(url)
    has_array_from_zarr = has_array.from_zarr(url)
    assert has_array_from_zarr.is_lazy
    assert_array_objects_equal(has_array_from_zarr, has_array)


@given(data=st.data(), url=abtem_st.temporary_path(allow_none=False))
@pytest.mark.parametrize(
    "has_array",
    [
        abtem_st.images,
        abtem_st.diffraction_patterns,
        abtem_st.waves,
        abtem_st.potential_array,
    ],
)
def test_from_zarr_legacy_format(data, has_array, url):
    # Files written by abTEM <= 1.0.9 store per-object "kwargs{i}"/"type{i}"
    # attributes instead of the canonical "metadata{i}"; they may hold any
    # ArrayObject subclass (e.g. Waves, PotentialArray), not just measurements.
    import zarr

    from abtem.array import from_zarr

    has_array = data.draw(has_array(lazy=False, device="cpu"))

    root = zarr.open(url, mode="w")
    root.create_array(name="array0", data=has_array.array, chunks=has_array.shape)
    root.attrs["kwargs0"] = has_array._pack_kwargs(
        has_array._copy_kwargs(exclude=("array",))
    )
    root.attrs["type0"] = has_array.__class__.__name__

    has_array_from_zarr = from_zarr(url).compute()
    assert_array_objects_equal(has_array_from_zarr, has_array)

    has_array_from_zarr = from_zarr(url, chunks="auto").compute()
    assert_array_objects_equal(has_array_from_zarr, has_array)


# ---- large-array zarr chunking (regression: whole-array single chunk hit a
# codec's 2**31-1 byte buffer limit, and a write that failed partway left a
# store with valid-looking metadata but silently-all-zero data) -------------


def test_safe_zarr_chunks_stays_under_budget():
    from abtem.array import _safe_zarr_chunks

    shape = (1025, 512, 512)
    chunks = _safe_zarr_chunks(shape, itemsize=8, max_bytes=10_000_000)

    nbytes = 8
    for c in chunks:
        nbytes *= c
    assert nbytes <= 10_000_000
    assert all(0 < c <= s for c, s in zip(chunks, shape))


def test_safe_zarr_chunks_no_op_when_already_small():
    from abtem.array import _safe_zarr_chunks

    shape = (4, 8, 8)
    assert _safe_zarr_chunks(shape, itemsize=8) == shape


def test_safe_zarr_chunks_never_splits_trailing_axes_when_avoidable():
    """Splitting an ArrayObject's base (measurement) axes -- e.g. a
    DiffractionPatterns' 2D image plane -- doesn't just change chunk
    granularity: several of abTEM's own lazy dask operations assume those
    axes are never chunked and silently compute wrong results if they are
    (see test_measure.py's interpolate_line regression). n_fixed_trailing_axes
    must be respected whenever shrinking the leading (ensemble) axis alone is
    enough to fit the budget."""
    from abtem.array import _safe_zarr_chunks

    shape = (1024, 256, 256)
    chunks = _safe_zarr_chunks(
        shape, itemsize=8, max_bytes=1_000_000, n_fixed_trailing_axes=2
    )
    assert chunks[-2:] == shape[-2:]
    assert chunks[0] < shape[0]


def test_safe_zarr_chunks_falls_back_to_trailing_axes_if_unavoidable():
    """If even a single element along every leading axis still exceeds the
    budget, there is no choice but to also split the trailing axes -- this
    must not raise or loop forever."""
    from abtem.array import _safe_zarr_chunks

    shape = (1, 2048, 2048)
    chunks = _safe_zarr_chunks(
        shape, itemsize=8, max_bytes=1_000_000, n_fixed_trailing_axes=2
    )
    nbytes = 8
    for c in chunks:
        nbytes *= c
    assert nbytes <= 1_000_000
    assert chunks[-2:] != shape[-2:]


def _make_dp(n_energy, gpts, seed=0):
    import dask.array as da
    import numpy as np

    import abtem
    from abtem.measurements import DiffractionPatterns

    rng = np.random.default_rng(seed)
    array = rng.random((n_energy, gpts, gpts))
    lazy_array = da.from_array(array, chunks=(1, gpts, gpts))
    dp = DiffractionPatterns.from_array_and_metadata(
        lazy_array,
        axes_metadata=[
            OrdinalAxis(label="energy", values=tuple(range(n_energy))),
            abtem.core.axes.ReciprocalSpaceAxis(sampling=0.1, label="x", units="1/A"),
            abtem.core.axes.ReciprocalSpaceAxis(sampling=0.1, label="y", units="1/A"),
        ],
    )
    return dp, array


def test_from_zarr_auto_chunks_never_splits_base_axes(tmp_path):
    """from_zarr(url, chunks="auto") must not let dask's own auto-chunking
    heuristic split an ArrayObject's base (measurement) axes -- several of
    abTEM's own lazy operations (e.g. interpolate_line) assume those are
    never chunked. chunks=None (the default) already avoids this by
    mirroring whatever to_zarr actually wrote (which itself never splits
    base axes); explicitly requesting "auto" used to bypass that protection
    since dask's own heuristic doesn't know which axes are which."""
    import dask

    import abtem.array as abtem_array_module

    dp, _ = _make_dp(n_energy=2, gpts=64)
    url = str(tmp_path / "dp_auto.zarr")
    dp.to_zarr(url)

    with dask.config.set({"array.chunk-size": "1KiB"}):
        loaded = abtem_array_module.from_zarr(url, chunks="auto")

    assert loaded.array.chunks[-2:] == ((64,), (64,))


def test_to_zarr_never_chunks_base_axes(tmp_path, monkeypatch):
    """Regression: the spatial (base) axes of a DiffractionPatterns are much
    larger than its ensemble (energy) axis here, so a naive "always shrink
    the largest axis" policy would chunk the spatial plane first -- which
    several lazy dask operations (e.g. interpolate_line) silently compute
    wrong results against. to_zarr must chunk only the ensemble axis.

    The directory and zip writers take their chunks from the same
    _safe_zarr_chunks call, so one store type is enough here; the test below
    writes several chunks to both."""
    import zarr

    import abtem.array as abtem_array_module

    monkeypatch.setattr(abtem_array_module, "_MAX_ZARR_CHUNK_BYTES", 1_000_000)

    dp, _ = _make_dp(n_energy=8, gpts=256)
    url = str(tmp_path / "dp_base")
    dp.to_zarr(url)

    zarr_array = zarr.open(url, mode="r")["array0"]
    assert zarr_array.chunks[-2:] == zarr_array.shape[-2:]
    assert zarr_array.chunks[0] < zarr_array.shape[0]


@pytest.mark.parametrize("suffix", ["", ".zip"])
def test_to_zarr_writes_multiple_chunks_not_one_giant_chunk(tmp_path, monkeypatch, suffix):
    """A single whole-array zarr chunk hits a codec's 2**31-1 byte buffer
    limit for any reasonably large array (regression: this used to always
    happen via chunks=computed_array.shape). Force a tiny budget so a small
    test array reproduces the same "must be split" condition, and check the
    written array is actually split -- and still round-trips correctly."""
    import numpy as np
    import zarr

    import abtem.array as abtem_array_module

    monkeypatch.setattr(abtem_array_module, "_MAX_ZARR_CHUNK_BYTES", 10_000)

    dp, array = _make_dp(n_energy=8, gpts=16)
    url = str(tmp_path / f"dp{suffix}")
    dp.to_zarr(url)

    if suffix == ".zip":
        store = zarr.storage.ZipStore(url, mode="r")
        root = zarr.open(store=store, mode="r")
    else:
        root = zarr.open(url, mode="r")

    zarr_array = root["array0"]
    assert zarr_array.chunks != zarr_array.shape

    if suffix == ".zip":
        store.close()

    loaded = abtem_array_module.from_zarr(url).compute()
    np.testing.assert_allclose(loaded.array, array)


@pytest.mark.parametrize("suffix", ["", ".zip"])
def test_to_zarr_cleans_up_on_failed_write(tmp_path, monkeypatch, suffix):
    """A write that fails partway (e.g. a chunk still over a codec's buffer
    limit) must not leave behind a store with valid-looking metadata but
    missing chunk data -- previously silently readable back as all zeros
    (zarr's fill_value for a declared-but-never-written chunk)."""
    import zarr

    def _raising_create_array(self, *args, **kwargs):
        raise ValueError("Codec does not support buffers of > 2147483647 bytes")

    monkeypatch.setattr(zarr.Group, "create_array", _raising_create_array)

    dp, _ = _make_dp(n_energy=4, gpts=8)
    url = str(tmp_path / f"dp{suffix}")
    with pytest.raises(ValueError, match="Codec does not support buffers"):
        dp.to_zarr(url)

    assert not os.path.exists(url)


@given(data=st.data())
@lazy_params
@devices
@pytest.mark.parametrize("destination", ["cpu", gpu])
# copy_to_device is ArrayObject's own for every class but SMatrixArray, which also
# moves its wave vectors.
@pytest.mark.parametrize("has_array", [abtem_st.images, abtem_st.s_matrix_array])
def test_to_cpu(data, has_array, lazy, device, destination):
    has_array = data.draw(has_array(lazy=lazy, device=device))
    has_array = has_array.copy_to_device(device=destination)
    assert_array_matches_device(has_array.array, destination)
    has_array.compute()
    assert_array_matches_device(has_array.array, destination)


def _with_array(array_object, array):
    """A copy of ``array_object`` with every attribute but the array kept."""
    kwargs = array_object._copy_kwargs(exclude=("array",))
    kwargs["array"] = array
    return array_object.__class__(**kwargs)


def _distinct_twin(array_object):
    """Same type, shape, axes and metadata as ``array_object``, but different
    values everywhere -- so a stack or concatenation that drops, duplicates
    or reorders an operand cannot go unnoticed."""
    return _with_array(array_object, array_object.array * 2 + 1)


@given(data=st.data())
@lazy_params
@devices
@pytest.mark.parametrize("has_array", ALL_HAS_ARRAY)
def test_stacks_two_objects(data, has_array, lazy, device):
    first = data.draw(has_array(lazy=lazy, device=device))
    second = _distinct_twin(first)

    stack_axis = OrdinalAxis(label="_test_stack", values=(10, 20))
    stacked = stack((first, second), axis_metadata=stack_axis, axis=0)

    assert stacked.is_lazy == lazy
    assert stacked.shape == (2,) + first.shape
    # stack() keeps the operands' metadata and prepends the new axis.
    assert stacked.metadata == first.metadata
    assert stacked.ensemble_axes_metadata[0] == stack_axis
    assert stacked.ensemble_axes_metadata[1:] == first.ensemble_axes_metadata

    # Indexing an OrdinalAxis adds {label: value} to the metadata.
    for i, original in enumerate((first, second)):
        expected = _with_array(original, original.array)
        expected._metadata = {
            **original.metadata,
            "_test_stack": stack_axis.values[i],
        }
        assert_array_objects_equal(stacked[i], expected)


@given(data=st.data())
@lazy_params
@devices
@pytest.mark.parametrize("has_array", HAS_ARRAY_NO_POTENTIAL)
def test_from_array_and_metadata(data, has_array, lazy, device):
    has_array = data.draw(has_array(lazy=lazy, device=device))
    new = has_array.__class__.from_array_and_metadata(
        has_array.array, has_array.axes_metadata, has_array.metadata
    )
    assert_array_objects_equal(new, has_array)


@given(data=st.data())
@lazy_params
@devices
@pytest.mark.parametrize("has_array", HAS_ARRAY_NO_POTENTIAL)
def test_concatenate_matches_its_parts(data, has_array, lazy, device):
    first = data.draw(has_array(lazy=lazy, device=device))

    # Draw only among the axes that can be concatenated, instead of drawing
    # any axis and rejecting with assume() (which threw away most draws).
    # An object without one gets a concatenable length-1 ensemble axis.
    concatenable = [
        i
        for i, axis_metadata in enumerate(first.ensemble_axes_metadata)
        if axis_metadata._concatenate
    ]
    if not concatenable:
        first = first.expand_dims((0,), axis_metadata=[OrdinalAxis(values=(0,))])
        concatenable = [0]
    axis = data.draw(st.sampled_from(concatenable))

    second = _distinct_twin(first)
    concatenated = concatenate((first, second), axis=axis)

    assert concatenated.is_lazy == lazy
    n = first.shape[axis]
    expected_shape = list(first.shape)
    expected_shape[axis] = 2 * n
    assert concatenated.shape == tuple(expected_shape)

    head = (slice(None),) * axis + (slice(0, n),)
    tail = (slice(None),) * axis + (slice(n, 2 * n),)
    assert_array_objects_equal(concatenated[head], first)

    # The tail's axis metadata legitimately differs from `second`'s (a
    # concatenated LinearAxis continues its offset), so only the values and
    # the metadata dict are compared for it.
    tail = concatenated[tail].compute().to_cpu()
    assert tail.metadata == second.metadata
    np.testing.assert_array_equal(
        asnumpy(tail.array), asnumpy(second.compute().to_cpu().array)
    )


def _scanned_images(device, lazy, x_offset=0.25, y_offset=-0.2, n=(8, 9)):
    """Images over a scan whose axes have different lengths (8 and 9)."""
    host = np.arange(np.prod(n) * 6 * 5, dtype=np.float32).reshape(n + (6, 5))
    images = Images(
        copy_to_device(host, device),
        sampling=0.2,
        ensemble_axes_metadata=[
            ScanAxis(label="x", sampling=0.5, offset=x_offset),
            ScanAxis(label="y", sampling=0.4, offset=y_offset),
        ],
    )
    return images.ensure_lazy() if lazy else images


@lazy_params
@devices
@pytest.mark.parametrize(
    "other_kwargs, differing_axis",
    [
        ({"x_offset": 2.25}, 0),
        ({"y_offset": 0.2}, 1),
    ],
)
def test_stack_raises_for_members_with_different_axes(
    other_kwargs, differing_axis, lazy, device
):
    first = _scanned_images(device, lazy)
    second = _scanned_images(device, lazy, **other_kwargs)

    with pytest.raises(ValueError, match=f"axis {differing_axis}"):
        stack((first, second), ("a", "b"))


@lazy_params
@devices
@pytest.mark.parametrize(
    "other_kwargs, fields",
    [
        ({"x_offset": 2.25}, ["offset 0.25 vs 2.25"]),
        ({"y_offset": 0.2}, ["offset -0.2 vs 0.2"]),
    ],
)
def test_the_error_of_a_stack_names_the_differing_field_and_both_values(
    other_kwargs, fields, lazy, device
):
    first = _scanned_images(device, lazy)
    second = _scanned_images(device, lazy, **other_kwargs)

    with pytest.raises(ValueError) as error:
        stack((first, second), ("a", "b"))

    for field in fields:
        assert field in str(error.value)
    assert "sampling" not in str(error.value)


@lazy_params
@devices
def test_the_error_of_a_stack_names_the_sampling_of_a_reversed_scan(lazy, device):
    images = _scanned_images(device, lazy)

    with pytest.raises(ValueError) as error:
        stack((images[::-1], images), ("a", "b"))

    message = str(error.value)
    assert "sampling -0.5 vs 0.5" in message
    assert "offset 3.75 vs 0.25" in message


def test_the_error_of_a_stack_names_the_types_of_axes_of_different_classes():
    images = _scanned_images("cpu", False)
    other = images.copy()
    other._ensemble_axes_metadata[0] = RealSpaceAxis(
        label="x", sampling=0.5, offset=0.25
    )

    with pytest.raises(ValueError, match="type ScanAxis vs RealSpaceAxis"):
        stack((images, other), ("a", "b"))


_NUMBERS = tuple(np.linspace(0, 4.9, 50))
_LETTERS = tuple("ab" * 24) + ("c", "c")


@pytest.mark.parametrize(
    "values, other_values, field",
    [
        # differing only at the last of many elements, which a shortened printout of
        # the whole tuple would cut off
        (_NUMBERS, _NUMBERS[:-1] + (5.0,), "values[49] 4.9 vs 5.0"),
        (_NUMBERS, _NUMBERS[:-1] + (5.0, 6.0), "values of length 50 vs 51"),
        # elements that are not numbers
        (_LETTERS, _LETTERS[:-1] + ("d",), "values[49] c vs d"),
    ],
)
def test_the_error_of_a_stack_names_the_differing_element_of_a_long_axis(
    values, other_values, field
):
    images = Images(
        np.ones((50, 6, 5), dtype=np.float32),
        sampling=0.2,
        ensemble_axes_metadata=[OrdinalAxis(label="t", values=values)],
    )
    other = Images(
        np.ones((len(other_values), 6, 5), dtype=np.float32),
        sampling=0.2,
        ensemble_axes_metadata=[OrdinalAxis(label="t", values=other_values)],
    )

    with pytest.raises(ValueError, match=re.escape(field)):
        stack((images, other), ("a", "b"))


def test_the_error_of_a_stack_names_the_values_of_zero_dimensional_array_fields():
    first, second = (
        Images(
            np.ones((3, 6, 5), dtype=np.float32),
            sampling=0.2,
            ensemble_axes_metadata=[
                ScanAxis(label="x", sampling=np.array(sampling), offset=0.0)
            ],
        )
        for sampling in (0.5, 0.6)
    )

    with pytest.raises(ValueError, match=re.escape("sampling 0.5 vs 0.6")):
        stack((first, second), ("a", "b"))


def test_the_error_of_a_stack_of_probes_names_the_differing_defocus():
    first, second = (
        abtem.Probe(
            energy=100e3, semiangle_cutoff=20, gpts=32, extent=10, defocus=defocus
        ).build()
        for defocus in (np.linspace(0, 100, 3), np.linspace(0, 200, 3))
    )

    with pytest.raises(ValueError, match=re.escape("values[1] -50.0 vs -100.0")):
        stack((first, second))


def _images_with_axes_of_the_base_as_ensemble_axes(device, lazy):
    """Images whose leading axes are those of `_ordinal_scanned_images`'s, and more:
    the members have a different number of axes while the first ones agree."""
    first = _ordinal_scanned_images(device, lazy, n_a=3)
    leading = [axis.copy() for axis in first.axes_metadata]
    host = np.ones((3, 9, 6, 5, 6, 5), dtype=np.float32)
    second = Images(
        copy_to_device(host, device),
        sampling=0.2,
        ensemble_axes_metadata=leading,
    )
    return first, (second.ensure_lazy() if lazy else second)


@lazy_params
@devices
def test_stack_raises_for_members_with_a_different_number_of_axes(lazy, device):
    first, second = _images_with_axes_of_the_base_as_ensemble_axes(device, lazy)

    with pytest.raises(ValueError, match="4 and 6 axes"):
        stack((first, second), ("a", "b"))


@lazy_params
@devices
def test_concatenate_raises_for_members_with_a_different_number_of_axes(lazy, device):
    first, second = _images_with_axes_of_the_base_as_ensemble_axes(device, lazy)

    with pytest.raises(ValueError, match="4 and 6 axes"):
        concatenate((first, second), axis=0)


@lazy_params
@devices
def test_stack_raises_for_the_two_halves_of_a_scan(lazy, device):
    images = _scanned_images(device, lazy)

    with pytest.raises(ValueError, match="axis 0 'x'"):
        stack((images[:4], images[4:]), ("a", "b"))


@lazy_params
@devices
def test_stack_raises_for_a_reversed_scan_and_its_original(lazy, device):
    images = _scanned_images(device, lazy)

    with pytest.raises(ValueError, match="axis 0 'x'"):
        stack((images[::-1], images), ("a", "b"))


@lazy_params
@devices
def test_stack_of_members_with_identical_axes_keeps_them(lazy, device):
    first = _scanned_images(device, lazy)
    second = _distinct_twin(first)

    stacked = stack((first, second), ("a", "b"))

    assert stacked.ensemble_axes_metadata[1:] == first.ensemble_axes_metadata
    for i, member in enumerate((first, second)):
        np.testing.assert_array_equal(
            asnumpy(stacked[i].compute().array), asnumpy(member.compute().array)
        )


@lazy_params
def test_stack_of_indexed_diffraction_patterns_raises_for_members_with_different_axes(
    lazy,
):
    """`IndexedDiffractionPatterns` has a `_stack` of its own."""
    # only the axes metadata is compared, so the device does not matter
    patterns = DiffractionPatterns(
        np.random.default_rng(0).random((4, 17, 21)).astype(np.float32),
        sampling=0.5,
        metadata={"energy": 100e3},
        ensemble_axes_metadata=[ScanAxis(label="x", sampling=0.5, offset=0.25)],
    )
    if lazy:
        patterns = patterns.ensure_lazy()
    indexed = patterns.index_diffraction_spots(cell=4.0)

    with pytest.raises(ValueError, match="axis 0 'x'"):
        stack((indexed[:2], indexed[2:]), ("a", "b"))

    stacked = stack((indexed[:2], indexed[:2].copy()), ("a", "b"))
    assert stacked.shape[:2] == (2, 2)


def _ordinal_scanned_images(device, lazy, n_a, y_offset=-0.2):
    host = np.ones((n_a, 9, 6, 5), dtype=np.float32)
    images = Images(
        copy_to_device(host, device),
        sampling=0.2,
        ensemble_axes_metadata=[
            OrdinalAxis(label="a", values=tuple(range(n_a))),
            ScanAxis(label="y", sampling=0.4, offset=y_offset),
        ],
    )
    return images.ensure_lazy() if lazy else images


@lazy_params
@devices
def test_concatenate_raises_for_members_with_different_axes_besides_the_joined_one(
    lazy, device
):
    first = _ordinal_scanned_images(device, lazy, n_a=3)
    second = _ordinal_scanned_images(device, lazy, n_a=2, y_offset=0.2)

    with pytest.raises(ValueError, match="axis 1 'y'"):
        concatenate((first, second), axis=0)


@lazy_params
@devices
def test_concatenate_of_members_with_identical_other_axes_joins_them(lazy, device):
    first = _ordinal_scanned_images(device, lazy, n_a=3)
    second = _ordinal_scanned_images(device, lazy, n_a=2)

    joined = concatenate((first, second), axis=0)

    assert joined.shape == (5, 9, 6, 5)
    assert joined.ensemble_axes_metadata[0].values == (0, 1, 2, 0, 1)


@pytest.mark.parametrize("axis", [0, -4])
def test_concatenate_raises_with_a_message_for_a_joined_axis_that_cannot_be_joined(
    axis,
):
    # the error is raised before any array work, so the device does not matter
    images = _scanned_images("cpu", False)

    with pytest.raises(RuntimeError, match="along the ScanAxis 'x'"):
        concatenate((images[:4], images[4:]), axis=axis)


# @given(data=st.data())
# def test_ensemble_blocks(data):
#     array_object = data.draw(random_array_object(lazy=True))
#
#     blocks = array_object.ensemble_blocks().compute()
#
#     concat_array_object = concat_array_object_ensemble_blocks(blocks)
#
#     assert array_object.compute() == concat_array_object

# array_object = data.draw(random_array_object())
#
# array_object = array_object.ensure_lazy()
#
# chunks = data.draw(random_chunks(array_object.ensemble_shape)).example()
#
# array_object = array_object.rechunk(chunks=chunks)
#
# blocks = array_object.ensemble_blocks().compute()
#
# concat_array_object = concat_array_object_ensemble_blocks(blocks)
#
# assert array_object.compute() == concat_array_object


class TestStackAndHyperspyTrustTheRealArrayType:
    """A detector's `to_cpu=True` (the default) moves a measurement's array
    to `numpy` without updating the object's own `.device` label, so
    `.device` can say `"gpu"` while `.array` is already a plain `ndarray`.
    `ArrayObject._stack` and `.to_hyperspy` used to pick their array module
    from that possibly-stale `.device` label instead of the real `.array`
    type, and crashed handing a `numpy.ndarray` to `cupy.stack`/
    `cupy.moveaxis`. Fixing the underlying label inconsistency itself is out
    of scope here (see the issue file) -- these tests only pin down that the
    two consumers no longer trust it.
    """

    @staticmethod
    def _stale_label_measurement(device):
        import ase

        import abtem

        atoms = ase.Atoms(
            "BN", positions=[(2.0, 2.0, 1.0), (4.0, 4.0, 1.0)], cell=(8, 8, 4),
            pbc=True,
        )
        with abtem.config.set({"device": device}):
            pot = abtem.Potential(
                atoms, gpts=(32, 32), slice_thickness=2.0, device=device
            )
            probe = abtem.Probe(
                semiangle_cutoff=20, energy=60e3, extent=(8.0, 8.0), gpts=(32, 32)
            )
            scan = abtem.GridScan(
                start=(0, 0), end=(1, 1), gpts=(2, 2), fractional=True,
                potential=pot,
            )
            # to_cpu=True is the AnnularDetector default; spelled out here
            # since it's the whole reason .array and .device disagree.
            return probe.scan(
                potential=pot, scan=scan,
                detectors=abtem.AnnularDetector(inner=0, outer=30, to_cpu=True),
                lazy=False,
            )

    # Parametrized over the accelerator rather than gated on CUDA: Metal
    # results carry the same stale label, for the same reason, and the
    # consumers below must not trust it there either.
    @pytest.mark.parametrize("device", [gpu])
    def test_precondition_device_label_disagrees_with_array_type(self, device):
        """Pins down the setup every test below depends on, so a future fix
        to the underlying label inconsistency (out of scope here) doesn't
        silently turn these into tests of nothing."""
        import numpy as np

        m = self._stale_label_measurement(device)
        assert isinstance(m.array, np.ndarray)
        assert m.device == device

    @pytest.mark.parametrize("device", [gpu])
    def test_stack_does_not_crash_on_a_stale_device_label(self, device):
        import numpy as np

        m = self._stale_label_measurement(device)
        stacked = stack(
            (m, m), axis_metadata=OrdinalAxis(values=(0, 1)), axis=0
        )
        assert np.array_equal(
            np.asarray(stacked.array), np.stack([np.asarray(m.array)] * 2, axis=0)
        )

    @pytest.mark.parametrize("device", [gpu])
    def test_to_hyperspy_does_not_crash_on_a_stale_device_label(
        self, monkeypatch, device
    ):
        """hyperspy isn't installed in every environment this suite runs
        in; stubbing its two signal classes lets this test exercise the
        real to_hyperspy code path -- including the line that crashed --
        everywhere, rather than only wherever hyperspy happens to be
        installed. A version of this test gated behind hyperspy's presence
        (test_hyperspy.py's own skipif) would silently skip in exactly the
        environments where this regression would go unnoticed."""
        import types

        import numpy as np

        import abtem.array as abtem_array_module

        class _FakeSignal:
            def __init__(self, data, axes=None):
                self.data = data

            def as_lazy(self):
                return self

        monkeypatch.setattr(
            abtem_array_module,
            "hs",
            types.SimpleNamespace(
                signals=types.SimpleNamespace(
                    Signal1D=_FakeSignal, Signal2D=_FakeSignal
                )
            ),
        )
        m = self._stale_label_measurement(device)
        sig = m.to_hyperspy()
        # transpose=True (the default) is what exercises the crashing line
        # (xp.moveaxis); for this measurement -- base_dims=2, no ensemble
        # axes -- that reverses the two base axes, i.e. a plain transpose.
        assert np.array_equal(np.asarray(sig.data), np.asarray(m.array).T)


class TestBaseLessArrayObject:
    """`-len(self.base_shape)` is `-0` for a base-less object (`base_shape == ()`),
    and Python has no negative zero: `[: -0]` is `[:0]`, always empty, and
    `[-0 :]` is `[0:]`, always everything. Five sites in `abtem/array.py` used
    that form; `MeasurementsEnsemble` (`abtem/measurements.py`, `_base_dims = 0`)
    is the base-less class, reachable from public API via
    `Images.to_measurement_ensemble()`.
    """

    @staticmethod
    def _ensemble(chunks=None):
        import abtem

        atoms = si_cubic_atoms()
        potential = abtem.Potential(atoms, gpts=(64, 64), slice_thickness=2.0)
        probe = abtem.Probe(energy=100e3, semiangle_cutoff=20)
        scan = abtem.GridScan(start=(0, 0), end=(2, 2), sampling=1.0)
        with abtem.config.set({"fft": "numpy"}):
            images = probe.scan(
                potential,
                scan=scan,
                detectors=abtem.AnnularDetector(inner=50, outer=140),
                lazy=True,
            )
            m = images.to_measurement_ensemble()
        assert m.base_shape == ()
        if chunks is not None:
            m = m.rechunk(chunks)
        return m

    def test_squeeze_removes_a_length_one_ensemble_axis(self):
        m = self._ensemble()
        sliced = m[0:1]
        assert sliced.shape == (1, 2)
        assert sliced.squeeze().shape == (2,)

    def test_has_base_chunks_is_false_with_no_base_dims(self):
        m = self._ensemble(chunks=(1, 1))
        assert m.array.chunks == ((1, 1), (1, 1))
        assert m._has_base_chunks is False

    def test_no_base_chunks_is_a_no_op(self):
        m = self._ensemble(chunks=(1, 1))
        before = m.array.chunks
        after = m.no_base_chunks().array.chunks
        assert after == before

    def test_partition_args_does_not_raise(self):
        m = self._ensemble()
        m._partition_args()  # used to raise ValueError

    def test_apply_transform_reaches_every_ensemble_axis(self):
        """`ArrayObject.apply_transform`'s blockwise callback sliced ensemble
        axes off with the same -0 bug (`_apply_transform`'s `base_ndims`
        argument), so applying any `ArrayObjectTransform` to a base-less
        object either crashed (axes-metadata/array-ndim mismatch) or silently
        dropped every ensemble axis."""
        from abtem.transform import TransformFromFunc

        m = self._ensemble()

        def double(array_object, **kwargs):
            return array_object.array * 2

        transformed = TransformFromFunc(func=double, func_kwargs={}).apply(m)
        assert transformed.shape == m.shape

        import numpy as np

        assert np.allclose(
            np.asarray(transformed.compute().array),
            np.asarray(m.compute().array) * 2,
        )


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_arithmetic_with_array_of_own_device(device):
    # A measurement on the GPU combined with a CuPy array (and on the CPU with a
    # NumPy array) used to raise NotImplementedError for the CuPy case.
    import numpy as np

    import abtem
    from abtem.core.backend import get_array_module

    xp = get_array_module(device)
    host = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    images = abtem.Images(
        xp.asarray(host),
        sampling=0.1,
        ensemble_axes_metadata=[OrdinalAxis(values=(0, 1))],
    )
    factor = np.array([2.0, 3.0], dtype=np.float32)[:, None, None]

    for result, expected in (
        (images * xp.asarray(factor), host * factor),
        (images - xp.asarray(factor), host - factor),
        (images / xp.asarray(factor), host / factor),
        (xp.asarray(factor) * images, factor * host),
        (xp.asarray(factor) - images, factor - host),
    ):
        assert_array_matches_device(result.array, device)
        np.testing.assert_allclose(result.to_cpu().array, expected)


def test_to_data_array_without_a_label_leaves_the_metadata_alone():
    xr = pytest.importorskip("xarray")
    import abtem

    waves = abtem.Waves(
        np.ones((16, 20), dtype=np.complex64), energy=100e3, sampling=0.1
    )
    assert "label" not in waves.metadata
    metadata_before = dict(waves.metadata)

    data_array = waves.to_data_array()

    assert isinstance(data_array, xr.DataArray)
    assert "long_name" not in data_array.attrs
    assert waves.metadata == metadata_before


def test_to_data_array_with_a_label_sets_long_name_on_the_copy_only():
    pytest.importorskip("xarray")
    import abtem

    waves = abtem.Waves(
        np.ones((16, 20), dtype=np.complex64),
        energy=100e3,
        sampling=0.1,
        metadata={"label": "psi"},
    )
    metadata_before = dict(waves.metadata)

    data_array = waves.to_data_array()

    assert data_array.attrs["long_name"] == "psi"
    assert waves.metadata == metadata_before


def test_to_data_array_does_not_share_nested_metadata_values():
    # elastic_diffuse_diffraction_patterns records its component names as a list
    # in the metadata.
    pytest.importorskip("xarray")
    import abtem

    waves = abtem.Waves(
        np.ones((16, 20), dtype=np.complex64),
        energy=100e3,
        sampling=0.1,
        metadata={"components": ["total", "elastic"]},
    )

    waves.to_data_array().attrs["components"].append("diffuse")

    assert waves.metadata["components"] == ["total", "elastic"]


def _held_on_the_cpu(device):
    """Lazy results of work on `device` that the detectors' default
    `to_cpu=True` (or an explicit `to_cpu()`) holds on the CPU."""
    atoms = ase.Atoms(
        "C2", positions=[(2.0, 2.0, 1.0), (1.0, 3.0, 2.0)], cell=(4, 3, 3)
    )
    kwargs = dict(gpts=(32, 24), slice_thickness=1.0, device=device)
    potential = abtem.Potential(atoms, **kwargs)
    phonons = abtem.Potential(
        abtem.FrozenPhonons(atoms, num_configs=2, sigmas=0.1, seed=1), **kwargs
    )
    scan = abtem.GridScan(
        start=(0, 0), end=(1, 1), gpts=(3, 2), fractional=True, potential=potential
    )
    probe = abtem.Probe(semiangle_cutoff=20, energy=100e3, device=device)
    s_matrix = abtem.SMatrix(
        potential=potential, energy=100e3, semiangle_cutoff=20, device=device
    )
    detector = abtem.PixelatedDetector(max_angle=30)
    return {
        "scan": lambda: probe.scan(potential, scan=scan, detectors=detector, lazy=True),
        "frozen phonon scan": lambda: probe.scan(
            phonons, scan=scan, detectors=detector, lazy=True
        ),
        "prism scan": lambda: s_matrix.scan(
            scan=scan, detectors=abtem.PixelatedDetector(max_angle=20), lazy=True
        ),
        "prism scan, chunked S-matrix": lambda: s_matrix.scan(
            scan=scan,
            detectors=abtem.PixelatedDetector(max_angle=20),
            disable_s_matrix_chunks=False,
            lazy=True,
        ),
        # one task per S-matrix ensemble member, the branch CUDA takes by default
        "prism scan, one task per member": lambda: s_matrix.scan(
            scan=scan,
            detectors=abtem.PixelatedDetector(max_angle=20),
            disable_s_matrix_chunks=True,
            lazy=True,
        ),
        "waves to_cpu": lambda: probe.multislice(potential, scan=scan, lazy=True)
        .to_cpu()
        .diffraction_patterns(),
    }


_DERIVED = {
    "itself": lambda m: m,
    "rechunk": lambda m: m.rechunk(-1),
    "index": lambda m: m[0],
    "sum": lambda m: m.sum(0),
    "multiply": lambda m: m * 2,
    "gaussian_filter": lambda m: m.gaussian_filter(0.1),
}


def scheduler_chosen_by_compute(result, monkeypatch):
    """The `scheduler` abTEM passes to `dask.compute` when `result` is computed."""
    schedulers = []
    compute = abtem.array.dask.compute

    def spy(*args, **kwargs):
        schedulers.append(kwargs.get("scheduler"))
        return compute(*args, **kwargs)

    monkeypatch.setattr(abtem.array.dask, "compute", spy)
    result.compute()
    return schedulers[0]


@devices
@pytest.mark.parametrize(
    "pipeline",
    [
        "scan",
        "frozen phonon scan",
        "prism scan",
        "prism scan, chunked S-matrix",
        "prism scan, one task per member",
        "waves to_cpu",
    ],
)
@pytest.mark.parametrize("derive", list(_DERIVED))
def test_results_of_accelerator_work_held_on_the_cpu_compute_synchronously(
    device, pipeline, derive, monkeypatch
):
    """Device work in a lazy result's graph selects the synchronous scheduler,
    with the global device left at 'cpu', for the result and for anything
    derived from it; a CPU result keeps dask's default scheduler."""
    with abtem.config.set({"device": "cpu"}):
        result = _DERIVED[derive](_held_on_the_cpu(device)[pipeline]())
        assert result.is_lazy
        scheduler = scheduler_chosen_by_compute(result, monkeypatch)

    assert scheduler == (None if device == "cpu" else "synchronous")


@pytest.mark.parametrize("derive", list(_DERIVED))
@pytest.mark.parametrize("marked", ["gpu", "mps", None])
def test_device_mark_stays_in_the_graph_of_derived_arrays(marked, derive):
    """A layer marked as running on a device makes `_is_gpu_array_object` or
    `_is_mps_array_object` true, for the marked device only, for the array object
    and for anything derived from it; an unmarked CPU array object is neither.
    The mark is what selects the synchronous scheduler for host results of
    device work. The test is device-independent (NumPy data, no accelerator
    needed), so it runs in the CPU-only CI and is not parametrized over devices."""
    images = Images(
        np.ones((3, 16, 20), dtype=np.float32),
        sampling=(0.5, 0.25),
        ensemble_axes_metadata=[OrdinalAxis(values=(1.0, 2.0, 3.0))],
    ).ensure_lazy(chunks=(1, -1, -1))
    if marked is not None:
        abtem.array._mark_device_work(images.array, marked)

    derived = _DERIVED[derive](images)

    assert derived.is_lazy
    assert abtem.array._is_gpu_array_object(derived) == (marked == "gpu")
    assert abtem.array._is_mps_array_object(derived) == (marked == "mps")


@devices
@lazy_params
def test_apply_func_calls_the_function_with_the_array_object(device, lazy):
    """`apply_func` calls the function with the array object -- for a lazy
    one, with each block as an eager array object carrying that block's
    ensemble axis metadata -- and keeps the array it returns."""
    array = np.arange(3 * 16 * 20, dtype=np.float32).reshape(3, 16, 20)
    images = Images(
        copy_to_device(array, device),
        sampling=(0.5, 0.25),
        ensemble_axes_metadata=[OrdinalAxis(values=(1.0, 2.0, 3.0))],
    )
    if lazy:
        images = images.ensure_lazy(chunks=(1, -1, -1))

    def scale(images, factor):
        assert not images.is_lazy
        xp = get_array_module(images.array)
        values = xp.asarray(images.ensemble_axes_metadata[0].values, dtype=np.float32)
        return images.array * values[:, None, None] * images.sampling[1] * factor

    result = images.apply_func(scale, factor=3.0)
    result = result.compute() if lazy else result

    assert isinstance(result, Images)
    expected = array * np.float32([1.0, 2.0, 3.0])[:, None, None] * 0.25 * 3.0
    np.testing.assert_allclose(
        asnumpy(result.array), expected, rtol=1e-6, atol=1e-6 * expected.max()
    )


def test_set_ensemble_axes_metadata_refuses_an_axis_that_does_not_fit():
    """The axis is checked against the array: a mismatch raises and leaves the
    old axis in place. The test sets metadata only, so it pins no device."""
    old_axis = OrdinalAxis(label="a", values=(1, 2, 3))
    images = Images(
        np.zeros((3, 4, 4)), sampling=0.1, ensemble_axes_metadata=[old_axis]
    )

    with pytest.raises(RuntimeError, match="ordinal axis"):
        images.set_ensemble_axes_metadata(OrdinalAxis(label="b", values=(10, 20)), 0)
    assert images.ensemble_axes_metadata[0] == old_axis

    new_axis = OrdinalAxis(label="b", values=(10, 20, 30))
    assert images.set_ensemble_axes_metadata(new_axis, 0) is images
    assert images.ensemble_axes_metadata[0] == new_axis


def test_set_ensemble_axes_metadata_leaves_a_list_shared_with_another_object_alone():
    """A refused axis is never written into the list the caller passed, and an
    accepted one is installed in a list of the object's own, so another object
    built from the same list keeps its axes. The test sets metadata only, so it
    pins no device."""
    axes = [OrdinalAxis(label="a", values=(1, 2, 3))]
    first = Images(np.zeros((3, 4, 4)), sampling=0.1, ensemble_axes_metadata=axes)
    second = Images(np.zeros((3, 4, 4)), sampling=0.1, ensemble_axes_metadata=axes)

    with pytest.raises(RuntimeError, match="ordinal axis"):
        first.set_ensemble_axes_metadata(OrdinalAxis(label="b", values=(10, 20)), 0)
    assert second.ensemble_axes_metadata[0].label == "a"
    assert axes[0].label == "a"

    first.set_ensemble_axes_metadata(OrdinalAxis(label="b", values=(10, 20, 30)), 0)
    assert first.ensemble_axes_metadata[0].label == "b"
    assert second.ensemble_axes_metadata[0].label == "a"
    assert axes[0].label == "a"


def test_set_ensemble_axes_metadata_refuses_an_energy_axis_contradicting_the_energy():
    """An `EnergyAxis` that does not hold the object's energy is refused, as the
    constructor refuses it. The test sets metadata only, so it pins no device."""
    old_axis = OrdinalAxis(label="a", values=(1, 2))
    waves = abtem.Waves(
        np.ones((2, 4, 4), np.complex64),
        sampling=0.1,
        energy=100e3,
        ensemble_axes_metadata=[old_axis],
    )

    with pytest.raises(ValueError, match="contradicts"):
        waves.set_ensemble_axes_metadata(EnergyAxis(values=(100e3, 200e3)), 0)
    assert waves.ensemble_axes_metadata[0] == old_axis


def _linear_axes():
    return [
        LinearAxis(label="z", sampling=0.7, offset=-1.3),
        RealSpaceAxis(label="z", sampling=0.7, offset=-1.3),
        ScanAxis(label="z", sampling=0.7, offset=-1.3),
        ReciprocalSpaceAxis(label="z", sampling=0.7, offset=-(9 // 2) * 0.7),
        ReciprocalSpaceAxis(
            label="z", sampling=0.7, offset=-(9 // 2) * 0.7, fftshift=False
        ),
    ]


def _linear_axis_id(axis):
    if isinstance(axis, ReciprocalSpaceAxis) and not axis.fftshift:
        return "ReciprocalSpaceAxis-unshifted"
    return type(axis).__name__


# (item, step of the slice or None for an index array, signed spacing of the members
# when they are evenly spaced), over 9 members
_LINEAR_AXIS_ITEMS = [
    (slice(None), 1, 1),
    (slice(1, 8, 2), 2, 2),
    (slice(None, None, 3), 3, 3),
    (slice(-4, None), 1, 1),
    (slice(1, -2), 1, 1),
    (slice(-7, -1, 2), 2, 2),
    (slice(None, None, -1), -1, -1),
    (slice(7, 1, -2), -2, -2),
    ([0, 3, 4, 8], None, None),
    (np.array([True, False, False, True, True, False, False, False, True]), None, None),
    ([1, 3, 5, 7], None, 2),
    (np.array([-8, -5, -2]), None, 3),
    ([4], None, 1),
    (np.arange(9) % 4 == 1, None, 4),
    (np.arange(9)[::-1], None, -1),
    ([8, 5, 2], None, -3),
]


@lazy_params
@devices
@pytest.mark.parametrize("axis", _linear_axes(), ids=_linear_axis_id)
@pytest.mark.parametrize("item, step, spacing", _LINEAR_AXIS_ITEMS)
def test_indexing_a_linear_ensemble_axis_keeps_the_coordinates_of_its_members(
    axis, item, step, spacing, lazy, device
):
    host = np.arange(9)[:, None, None] * 6.0 * np.ones((9, 3, 2))
    images = Images(
        copy_to_device(host, device), sampling=0.1, ensemble_axes_metadata=[axis]
    )
    if lazy:
        images = images.ensure_lazy(chunks=(4, -1, -1))

    indexed = images[item]
    new_axis = indexed.ensemble_axes_metadata[0]
    expected = np.asarray(axis.coordinates(9))[item]

    np.testing.assert_allclose(
        new_axis.coordinates(len(expected)), expected, rtol=0, atol=1e-12 * 9 * 0.7
    )
    np.testing.assert_array_equal(asnumpy(indexed.compute().array), host[item])

    # a positive step keeps the class, except that a ReciprocalSpaceAxis rounds
    # its offset to a whole multiple of its sampling, which a step breaks, and an
    # unshifted one is not linear in storage order; selecting every member keeps it.
    # A scan axis also keeps it for a reversed slice and for an index array of evenly
    # spaced members, its sampling being negative where the positions decrease.
    keeps_class = step is not None and step > 0
    if isinstance(axis, ScanAxis):
        keeps_class = spacing is not None
    if isinstance(axis, ReciprocalSpaceAxis):
        keeps_class = step == 1 and (axis.fftshift or item == slice(None))
    if keeps_class:
        assert type(new_axis) is type(axis)
        assert new_axis.sampling == pytest.approx(0.7 * spacing)
    else:
        assert type(new_axis) is NonLinearAxis
        assert (new_axis.label, new_axis.units) == (axis.label, axis.units)


@devices
@pytest.mark.parametrize(
    "items, expected",
    [
        ((-1, -2), (slice(2, 3), slice(3, 4))),
        ((2, 3), (slice(2, 3), slice(3, 4))),
        ((-1, -1), (slice(2, 3), slice(4, 5))),
        ((-1, slice(None)), (slice(2, 3), slice(None))),
    ],
)
def test_get_items_with_keepdims_keeps_a_negative_integer_as_a_length_one_axis(
    items, expected, device
):
    """A negative integer selects the member counted from the end, and the axes have
    different lengths so that an index resolved against the wrong one differs."""
    host = np.arange(3 * 5 * 2 * 2.0).reshape(3, 5, 2, 2)
    axes = [
        OrdinalAxis(label="a", values=(10, 11, 12)),
        OrdinalAxis(label="b", values=(0, 1, 2, 3, 4)),
    ]
    images = Images(
        copy_to_device(host, device), sampling=0.1, ensemble_axes_metadata=axes
    )

    kwargs = images.get_items(items, keepdims=True)

    np.testing.assert_array_equal(asnumpy(kwargs["array"]), host[expected])
    for new_axis, axis, item in zip(kwargs["ensemble_axes_metadata"], axes, expected):
        assert new_axis.values == axis.values[item]


@devices
def test_get_items_with_keepdims_and_a_new_axis_resolves_against_the_indexed_axis(
    device,
):
    """`None` adds an axis of the array without consuming an ensemble axis, so the
    integer after it is counted against the first ensemble axis."""
    host = np.arange(3 * 5 * 2 * 2.0).reshape(3, 5, 2, 2)
    images = Images(
        copy_to_device(host, device),
        sampling=0.1,
        ensemble_axes_metadata=[
            OrdinalAxis(label="a", values=(10, 11, 12)),
            OrdinalAxis(label="b", values=(0, 1, 2, 3, 4)),
        ],
    )

    kwargs = images.get_items((None, -1), keepdims=True)

    np.testing.assert_array_equal(asnumpy(kwargs["array"]), host[None, 2:3])


@devices
@pytest.mark.parametrize("item, start", [(0, 0), (2, 2), (-1, 2), (-3, 0)])
def test_get_items_with_keepdims_keeps_a_numpy_integer_as_a_length_one_axis(
    item, start, device
):
    host = np.arange(3 * 2 * 2.0).reshape(3, 2, 2)
    images = Images(
        copy_to_device(host, device),
        sampling=0.1,
        ensemble_axes_metadata=[OrdinalAxis(label="a", values=(10, 11, 12))],
    )

    kwargs = images.get_items((np.int64(item),), keepdims=True)

    assert kwargs["array"].shape == (1, 2, 2)
    np.testing.assert_array_equal(asnumpy(kwargs["array"]), host[start : start + 1])
    assert kwargs["ensemble_axes_metadata"][0].values == (10 + start,)


@pytest.mark.parametrize("item", [np.int64(3), np.int32(-4)])
def test_get_items_with_keepdims_raises_for_a_numpy_integer_out_of_range(
    item,
):
    # the error is raised before any array work, so the device does not matter
    images = Images(
        np.zeros((3, 2, 2)),
        sampling=0.1,
        ensemble_axes_metadata=[OrdinalAxis(values=(0, 1, 2))],
    )

    with pytest.raises(IndexError):
        images.get_items((item,), keepdims=True)


@pytest.mark.parametrize("item", [3, -4])
def test_get_items_with_keepdims_raises_an_index_error_out_of_range(item):
    # the error is raised before any array work, so the device does not matter
    images = Images(
        np.zeros((3, 5, 2, 2)),
        sampling=0.1,
        ensemble_axes_metadata=[
            OrdinalAxis(values=(0, 1, 2)),
            OrdinalAxis(values=(0, 1, 2, 3, 4)),
        ],
    )

    with pytest.raises(IndexError):
        images.get_items(item, keepdims=True)


@devices
def test_a_decreasing_index_array_on_a_scan_axis_reverses_it(device):
    """Evenly spaced decreasing members keep a scan axis, with the first selected
    position as offset and a negative sampling; uneven ones list their coordinates."""
    axis = ScanAxis(label="x", sampling=0.5, offset=0.25)
    images = Images(
        copy_to_device(np.zeros((6, 3, 2)), device),
        sampling=0.1,
        ensemble_axes_metadata=[axis],
    )

    reversed_axis = images[np.arange(6)[::-1]].ensemble_axes_metadata[0]
    uneven_axis = images[[5, 2, 1]].ensemble_axes_metadata[0]

    assert type(reversed_axis) is ScanAxis
    assert reversed_axis.offset == pytest.approx(2.75)
    assert reversed_axis.sampling == pytest.approx(-0.5)
    assert type(uneven_axis) is NonLinearAxis
    assert uneven_axis.values == pytest.approx((2.75, 1.25, 0.75))


def test_an_outer_index_of_scan_axes_raises_an_index_error():
    """The test indexes metadata only, so it pins no device."""
    images = Images(
        np.zeros((6, 6, 3, 2)),
        sampling=0.1,
        ensemble_axes_metadata=[
            ScanAxis(label="x", sampling=0.5, offset=0.0),
            ScanAxis(label="y", sampling=0.5, offset=0.0),
        ],
    )

    with pytest.raises(IndexError, match="one axis at a time"):
        images[np.ix_([0, 1], [2, 3])]


def test_a_reversed_scan_axis_indexed_again_lists_the_positions_it_selects():
    """The test indexes metadata only, so it pins no device."""
    images = Images(
        np.zeros((9, 3, 2)),
        sampling=0.1,
        ensemble_axes_metadata=[ScanAxis(label="x", sampling=0.5, offset=0.25)],
    )

    positions = 0.25 + 0.5 * np.arange(9)
    for steps in [
        (slice(None, None, -1), slice(None, None, -1)),
        (slice(None, None, -1), slice(1, 8, 3)),
        (slice(None, None, -2), slice(None, None, -1)),
    ]:
        indexed, expected = images, positions
        for step in steps:
            indexed, expected = indexed[step], expected[step]
        axis = indexed.ensemble_axes_metadata[0]
        assert type(axis) is ScanAxis
        np.testing.assert_allclose(
            axis.coordinates(len(expected)), expected, rtol=0, atol=1e-12
        )


def test_evenly_spaced_scan_positions_from_an_index_array_still_give_images():
    """Scan reductions find their scan axes by class, so patterns at evenly spaced
    scan positions listed by an index array still integrate to images. The test
    reduces host arrays only, so it pins no device."""
    scan_axes = [ScanAxis(label=label, sampling=0.5, offset=0.25) for label in "xy"]
    patterns = DiffractionPatterns(
        np.ones((5, 6, 8, 8)),
        sampling=0.1,
        ensemble_axes_metadata=scan_axes,
        metadata={"energy": 100e3},
    )

    images = patterns[[0, 2, 4]].integrate_radial(0, 10)

    assert type(images) is Images
    assert images.sampling == pytest.approx((1.0, 0.5))


@pytest.mark.parametrize("item", [slice(2, 5, -1), slice(-20, None, -1)])
def test_an_empty_reversed_slice_of_a_scan_axis_gives_an_empty_scan_axis(item):
    """The test indexes metadata only, so it pins no device."""
    images = Images(
        np.zeros((8, 3, 2)),
        sampling=0.1,
        ensemble_axes_metadata=[ScanAxis(label="x", sampling=0.5)],
    )

    indexed = images[item]

    assert indexed.shape == (0, 3, 2)
    assert type(indexed.ensemble_axes_metadata[0]) is ScanAxis
    # no positions have no direction, so the scan is not reversed
    assert indexed.ensemble_axes_metadata[0].sampling == pytest.approx(0.5)


@devices
def test_a_new_axis_before_a_stepped_linear_ensemble_axis(device):
    axis = LinearAxis(label="z", sampling=0.7, offset=-1.3)
    images = Images(
        copy_to_device(np.zeros((9, 3, 2)), device),
        sampling=0.1,
        ensemble_axes_metadata=[axis],
    )

    new_axis = images[None, 1::2].ensemble_axes_metadata[1]

    np.testing.assert_allclose(
        new_axis.coordinates(4), np.asarray(axis.coordinates(9))[1::2], atol=1e-12
    )


def test_a_type_error_inside_an_axis_getitem_propagates(monkeypatch):
    """A `TypeError` raised by an axis's own `__getitem__` is a bug in the axis,
    not a request for a plain copy of it. The test indexes metadata only, so it
    pins no device."""

    def broken(self, item):
        raise TypeError("a bug inside __getitem__")

    monkeypatch.setattr(OrdinalAxis, "__getitem__", broken)
    images = Images(
        np.zeros((3, 4, 4)),
        sampling=0.1,
        ensemble_axes_metadata=[OrdinalAxis(values=(1, 2, 3))],
    )

    with pytest.raises(TypeError, match="a bug inside __getitem__"):
        images[1:]


@lazy_params
@devices
@pytest.mark.parametrize(
    "item, chunks", [(slice(1, None, 2), (2, 2)), (slice(None, None, -2), (3, 2))]
)
def test_lazy_chunks_of_a_stepped_linear_ensemble_axis_carry_their_own_coordinates(
    item, chunks, lazy, device
):
    """The partition path indexes the already indexed axis with contiguous
    forward slices; each block's coordinates are those of its members, also where
    the sampling is negative."""
    images = Images(
        copy_to_device(np.zeros((9, 3, 2)), device),
        sampling=0.1,
        ensemble_axes_metadata=[ScanAxis(sampling=0.5, offset=1.0)],
    )
    if lazy:
        images = images.ensure_lazy(chunks=(4, -1, -1))
    indexed = images[item]
    expected = indexed.ensemble_axes_metadata[0].coordinates(sum(chunks))

    blocks = indexed._partition_ensemble_axes_metadata(chunks=(chunks,), lazy=False)

    for block, start, n in zip(blocks, np.cumsum((0,) + chunks), chunks):
        np.testing.assert_allclose(
            block[0].coordinates(n), expected[start : start + n], atol=1e-12
        )


@pytest.mark.parametrize("overwrite", [False, True])
def test_to_zarr_does_not_replace_other_files(tmp_path, overwrite):
    """An existing directory was emptied, whatever it held, also without
    overwrite=True."""
    images = Images(np.ones((4, 4), dtype=np.float32), sampling=0.1)
    folder = tmp_path / "results"
    (folder / "sub").mkdir(parents=True)
    (folder / "sub" / "raw.dat").write_text("data")
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr("notes.txt", "data")

    for path in (folder, folder / "sub" / "raw.dat", archive):
        with pytest.raises(FileExistsError, match="is not a zarr store"):
            images.to_zarr(path, overwrite=overwrite)
    assert (folder / "sub" / "raw.dat").read_text() == "data"
    with zipfile.ZipFile(archive) as file:
        assert file.namelist() == ["notes.txt"]


@pytest.mark.parametrize("name", ["images.zarr", "images.zip"])
def test_to_zarr_replaces_a_store_only_with_overwrite(tmp_path, name):
    path = tmp_path / name
    (tmp_path / "images.zarr").mkdir()  # an empty directory is not replaced
    for value, overwrite in ((1.0, False), (2.0, True)):
        images = Images(np.full((4, 4), value, dtype=np.float32), sampling=0.1)
        images.to_zarr(path, overwrite=overwrite)
        assert abtem.from_zarr(path).compute().array[0, 0] == value
    with pytest.raises(FileExistsError, match="overwrite=True"):
        images.to_zarr(str(path))
    assert abtem.from_zarr(path).compute().array[0, 0] == 2.0


def _probe(energy=200e3, tilt=(0.0, 0.0)):
    probe = abtem.Probe(
        energy=energy, semiangle_cutoff=25, extent=12, gpts=64, tilt=tilt
    )
    return probe.build(lazy=False)


@pytest.mark.parametrize("join", ["stack", "concatenate"])
def test_joined_waves_of_different_energies_have_no_single_energy(join):
    """Every member got the energy of the first, and with it wrong angles."""
    waves = [_probe(energy) for energy in (80e3, 200e3)]
    if join == "stack":
        joined = abtem.stack(waves, ("80 kV", "200 kV"))
        assert abtem.stack([waves[0]] * 2, ("a", "b")).energy == 80e3
    else:
        joined = abtem.concatenate([abtem.stack([w], ("a",)) for w in waves])
    assert joined.energy is None
    with pytest.raises(EnergyUndefinedError):
        abtem.AnnularDetector(0, 12).detect(joined)
    np.testing.assert_array_equal(joined.array[1], waves[1].array)


def test_stacked_waves_of_different_tilts():
    """Every member got the tilt of the first."""
    tilts = ((3.0, 2.0), (15.0, -4.0))
    waves = [_probe(tilt=tilt) for tilt in tilts]
    with pytest.raises(ValueError, match="different beam tilts"):
        abtem.stack(waves, ("a", "b"))
    with pytest.raises(ValueError, match="different beam tilts"):
        abtem.concatenate([abtem.stack([w], ("a",)) for w in waves])

    stacked = abtem.stack(waves, TiltAxis(values=tilts))
    assert stacked.base_tilt == (0.0, 0.0)
    assert [stacked[i].base_tilt for i in range(2)] == list(tilts)
