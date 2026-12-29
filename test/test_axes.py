"""Tests for abtem.core.axes, focused on LinearAxis (offset + sampling)
metadata under dask ensemble chunk partitioning.

Background: `ArrayObject._partition_ensemble_axes_metadata` and
`AxisMetadata._to_blocks` both partition an axis's metadata per dask chunk
via `axis[slic] if hasattr(axis, "__getitem__") else axis.copy()`.
`OrdinalAxis` (an explicit `values` tuple) has always supported this
correctly. `LinearAxis` and its subclasses (`RealSpaceAxis`, `ScanAxis`,
`ReciprocalSpaceAxis`) previously had no `__getitem__` at all, so every
chunk silently received an identical copy of the GLOBAL axis, including its
global `offset` -- any code that read a chunk's own axis metadata to recover
where that chunk sits (rather than just its size) got the wrong answer for
every chunk but the first, without any error.
"""
import dataclasses

import numpy as np
import pytest

from abtem.core.axes import (
    LinearAxis,
    OrdinalAxis,
    RealSpaceAxis,
    ReciprocalSpaceAxis,
    ScanAxis,
)
from abtem.core.chunks import iterate_chunk_ranges, validate_chunks


@pytest.mark.parametrize("axis_cls", [LinearAxis, RealSpaceAxis, ScanAxis])
def test_linear_axis_getitem_shifts_offset(axis_cls):
    axis = axis_cls(offset=10.0, sampling=0.5)

    sliced = axis[3:6]

    assert sliced.offset == pytest.approx(10.0 + 3 * 0.5)
    assert sliced.sampling == axis.sampling


def test_linear_axis_getitem_with_int():
    axis = RealSpaceAxis(offset=10.0, sampling=0.5)

    sliced = axis[4]

    assert sliced.offset == pytest.approx(10.0 + 4 * 0.5)


def test_linear_axis_getitem_with_length_one_tuple():
    """`iterate_chunk_ranges` always yields a tuple of slices, even when
    partitioning a single axis on its own -- this is what `_to_blocks`
    passes through, so it must be handled the same as the bare slice."""
    axis = RealSpaceAxis(offset=10.0, sampling=0.5)

    assert axis[(slice(3, 6),)].offset == axis[3:6].offset


def test_linear_axis_getitem_with_an_empty_slice():
    """A lazy axis of length 0 has the chunks `((0,),)`, which partition into
    one empty slice; the axis it gives starts where the empty range starts."""
    axis = RealSpaceAxis(offset=10.0, sampling=0.5)

    assert axis[3:3].offset == pytest.approx(11.5)
    assert axis[(slice(0, 0),)].offset == pytest.approx(10.0)

    (block,) = axis._to_blocks(((0,),)).compute()
    assert block == axis


@pytest.mark.parametrize(
    "bad_item",
    [slice(None, None, -1), slice(None, None, 2), slice(-3, None), slice(5, 2)],
)
def test_linear_axis_getitem_rejects_unsupported_slices(bad_item):
    """Strided, negative, or reversed slices cannot be represented by shifting
    `offset` alone, and `__getitem__` raises TypeError for them: it is the
    contract of the chunk partitioning, which never constructs such a slice.
    Indexing an array object goes through `_index_ensemble_axis` instead."""
    axis = RealSpaceAxis(offset=10.0, sampling=0.5)

    with pytest.raises(TypeError):
        axis[bad_item]


@pytest.mark.parametrize("axis_cls", [LinearAxis, RealSpaceAxis, ScanAxis])
@pytest.mark.parametrize("bad_item", [-1, -3, np.int64(-2), (-1,)])
def test_linear_axis_getitem_rejects_a_negative_integer(axis_cls, bad_item):
    """The axis does not know its length, so a negative integer cannot be resolved
    to a position."""
    axis = axis_cls(offset=10.0, sampling=0.5)

    with pytest.raises(TypeError, match="negative"):
        axis[bad_item]


def test_linear_axis_getitem_rejects_unsupported_types():
    axis = RealSpaceAxis(offset=10.0, sampling=0.5)

    with pytest.raises(TypeError):
        axis[np.array([0, 2, 3])]


@pytest.mark.parametrize(
    "use_tex, expected", [(True, "$0.5$"), (False, "0.5")], ids=["tex", "plain"]
)
def test_format_value_of_a_float_follows_the_use_tex_configuration(use_tex, expected):
    from abtem.core import config
    from abtem.core.axes import format_value

    with config.set({"visualize.use_tex": use_tex}):
        assert format_value(0.5, ".1f") == expected


def test_concatenating_an_axis_that_cannot_be_joined_names_it():
    axis = LinearAxis(label="a", _concatenate=False)

    with pytest.raises(RuntimeError, match="along the LinearAxis 'a'"):
        axis.concatenate(axis.copy())


def test_concatenating_axes_with_other_parameters_names_them():
    axis = OrdinalAxis(label="a", values=(1, 2))
    other = OrdinalAxis(label="b", values=(3, 4))

    with pytest.raises(RuntimeError, match="OrdinalAxis 'a' with the OrdinalAxis 'b'"):
        axis.concatenate(other)


def test_linear_axis_to_blocks_partitions_offset_per_chunk():
    """The regression this file exists for: partitioning a LinearAxis into
    multiple dask chunks must give each chunk its own, chunk-local offset --
    not an identical copy of the global one."""
    n = 8
    axis = RealSpaceAxis(offset=100.0, sampling=0.25)
    chunks = validate_chunks(shape=(n,), chunks=((3, 3, 2),))

    blocks = axis._to_blocks(chunks).compute()

    assert len(blocks) == 3
    starts = [0, 3, 6]
    for block, start in zip(blocks, starts):
        assert block.offset == pytest.approx(100.0 + start * 0.25)
        assert block.sampling == axis.sampling


def test_linear_axis_to_blocks_matches_direct_coordinates():
    """Cross-check against the axis's own `coordinates()`: each chunk's
    partitioned axis, re-expanded, must reproduce exactly the corresponding
    slice of the full axis's coordinates."""
    n = 11
    axis = ScanAxis(offset=-2.5, sampling=0.4)
    full_coordinates = np.array(axis.coordinates(n))

    chunks = validate_chunks(shape=(n,), chunks=((3, 4, 4),))
    blocks = axis._to_blocks(chunks).compute()

    for (_, (slic,)), block in zip(iterate_chunk_ranges(chunks), blocks):
        chunk_len = slic.stop - slic.start
        block_coordinates = np.array(block.coordinates(chunk_len))
        np.testing.assert_allclose(block_coordinates, full_coordinates[slic])


def test_ordinal_axis_still_partitions_correctly():
    """OrdinalAxis relied on `__getitem__` (via numpy indexing an explicit
    `values` array) before this fix and must be unaffected by it."""
    values = tuple(range(10, 20))
    axis = OrdinalAxis(values=values)
    chunks = validate_chunks(shape=(len(values),), chunks=((4, 4, 2),))

    blocks = axis._to_blocks(chunks).compute()

    assert [b.values for b in blocks] == [
        values[0:4],
        values[4:8],
        values[8:10],
    ]


def test_linear_axis_copy_still_works():
    """`.copy()` (used by the general fallback and elsewhere) must remain
    unaffected by adding `__getitem__`."""
    axis = RealSpaceAxis(offset=10.0, sampling=0.5, label="x")
    copied = axis.copy()

    assert copied is not axis
    assert dataclasses.asdict(copied) == dataclasses.asdict(axis)


@pytest.mark.parametrize("n", [1, 2, 7, 32, 33])
@pytest.mark.parametrize("fftshift", [True, False])
def test_reciprocal_space_axis_coordinates_match_fftfreq(n, fftshift):
    # An n-point DFT with real-space spacing d has frequencies np.fft.fftfreq(n, d)
    # in unshifted (zero-first) order, and np.fft.fftshift of that in centred order.
    # A reciprocal sampling dk means d = 1 / (n * dk). `offset` is the lowest
    # frequency of the centred grid, fftshift(fftfreq)[0] = -(n // 2) * dk, for
    # either storage order.
    sampling = 0.1
    axis = ReciprocalSpaceAxis(
        sampling=sampling, offset=-(n // 2) * sampling, fftshift=fftshift
    )

    expected = np.fft.fftfreq(n, d=1 / (n * sampling))
    if fftshift:
        expected = np.fft.fftshift(expected)

    np.testing.assert_allclose(axis.coordinates(n), expected, rtol=0, atol=1e-12)
