import random

import hypothesis.strategies as st
import numpy as np
import pytest
import strategies as abtem_st
from hypothesis import assume, example, given
from utils import ensure_is_tuple

from abtem.core.grid import Grid, GridUndefinedError
from abtem.core.utils import safe_ceiling_int


def grid_data(allow_none=False, allow_overdefined=True):
    data = {
        "gpts": abtem_st.gpts(allow_none=allow_none),
        "sampling": abtem_st.sampling(allow_none=allow_none),
        "extent": abtem_st.extent(allow_none=allow_none),
    }

    if not allow_overdefined:
        keys = [key for key in random.sample(data.keys(), 2)]
        data = {key: data[key] for key in keys}

    return st.fixed_dictionaries(data)


def unpack_grid_data(grid_data):
    return grid_data["gpts"], grid_data["extent"], grid_data["sampling"]


def is_grid_data_defining(extent, gpts, sampling):
    return sum([1 if grid_prop else 0 for grid_prop in (extent, gpts, sampling)]) > 1


def check_grid_consistent(extent, gpts, sampling):
    if is_grid_data_defining(extent, gpts, sampling):
        assert np.allclose(sampling, np.array(extent) / np.array(gpts))


@given(grid_data=grid_data())
# 1.0000000000000002 / 0.05 is 20.000000000000004 in floats; the grid has 20 points.
@example(grid_data={"gpts": None, "extent": 1.0000000000000002, "sampling": 0.05})
def test_create_grid(grid_data):
    grid = Grid(**grid_data)

    gpts, extent, sampling = unpack_grid_data(grid_data)

    if gpts is not None:
        assert grid.gpts == ensure_is_tuple(gpts, 2)

    if extent is not None:
        assert grid.extent == ensure_is_tuple(extent, 2)

    if sampling is not None:
        if extent is None:
            assert np.allclose(grid.sampling, ensure_is_tuple(sampling, 2))
        elif gpts is None:
            adjusted_sampling = tuple(
                e / safe_ceiling_int(e / d)
                for e, d in zip(
                    ensure_is_tuple(extent, 2), ensure_is_tuple(sampling, 2)
                )
            )
            assert np.allclose(grid.sampling, adjusted_sampling)


@given(grid_data=grid_data())
def test_grid_raises(grid_data):
    grid = Grid(**grid_data)

    if is_grid_data_defining(*unpack_grid_data(grid_data)):
        grid.check_is_defined()
    else:
        with pytest.raises(GridUndefinedError):
            grid.check_is_defined()


@given(grid_data=grid_data())
def test_grid_consistent(grid_data):
    grid = Grid(**grid_data)
    assume(is_grid_data_defining(*unpack_grid_data(grid_data)))
    check_grid_consistent(grid.extent, grid.gpts, grid.sampling)


@given(grid_data=grid_data(), new_gpts=abtem_st.gpts())
def test_gpts_change(grid_data, new_gpts):
    grid = Grid(**grid_data)

    grid.gpts = new_gpts
    assert (
        grid.gpts == ensure_is_tuple(new_gpts, 2) if new_gpts is not None else new_gpts
    )
    check_grid_consistent(grid.extent, grid.gpts, grid.sampling)


@given(grid_data=grid_data(), new_extent=abtem_st.extent())
def test_gpts_change(grid_data, new_extent):
    grid = Grid(**grid_data)

    grid.extent = new_extent
    assert (
        grid.extent == ensure_is_tuple(new_extent, 2)
        if new_extent is not None
        else new_extent
    )
    check_grid_consistent(grid.extent, grid.gpts, grid.sampling)


@given(grid_data=grid_data(), new_sampling=abtem_st.sampling())
# 1.8 / 0.06 is 30.000000000000004 in floats; the grid has 30 points.
@example(grid_data={"gpts": 32, "extent": 1.8}, new_sampling=0.06)
def test_sampling_change(grid_data, new_sampling):
    grid = Grid(**grid_data)

    grid.sampling = new_sampling
    if grid.extent is None:
        assert (
            grid.sampling == ensure_is_tuple(new_sampling, 2)
            if new_sampling is not None
            else new_sampling
        )
    else:
        adjusted_sampling = tuple(
            e / safe_ceiling_int(e / d)
            for e, d in zip(grid.extent, ensure_is_tuple(new_sampling, 2))
        )
        assert np.allclose(grid.sampling, adjusted_sampling)

    check_grid_consistent(grid.extent, grid.gpts, grid.sampling)


def test_gpts_of_an_exactly_dividing_sampling():
    from utils import exactly_dividing_lengths

    # 10.8 / 0.3 is 36.00000000000001 in floats; the grid still has 36 points.
    for extent, sampling, count in exactly_dividing_lengths():
        grid = Grid(extent=extent, sampling=sampling)
        assert grid.gpts == (count, count), (extent, sampling, grid.gpts, count)


@pytest.mark.parametrize("extent", [1.1, 3.7, 5.43, 7.3, 10.8, 13.37])
def test_gpts_round_trip_through_the_sampling(extent):
    for n in range(1, 200):
        grid = Grid(extent=extent, sampling=extent / n)
        assert grid.gpts == (n, n), (extent, n, grid.gpts)


@pytest.mark.parametrize("extent", [36.001, 36.0000002])
def test_gpts_still_round_up_a_genuine_remainder(extent):
    assert Grid(extent=extent, sampling=1.0).gpts == (37, 37)
