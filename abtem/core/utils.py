"""Module for various convenient utilities."""

from __future__ import annotations

import copy
import inspect
import itertools
import os
import sys
import warnings
from typing import Any, Optional, Self, Sequence, TypeGuard, TypeVar, overload

import dask.array as da
import numpy as np
from dask.base import is_dask_collection
from dask.delayed import Delayed

from abtem.core.backend import get_array_module
from abtem.core.config import config

T = TypeVar("T", float, int, bool)


np.ndarray(())


def cos_sin_deg(angle: float) -> tuple[float, float]:
    """Cosine and sine of an angle given in degrees."""
    angle_rad = np.deg2rad(angle)
    return np.cos(angle_rad), np.sin(angle_rad)


def number_to_tuple(
    value: T | tuple[T, ...], dimension: Optional[int] = None
) -> tuple[T, ...]:
    if isinstance(value, (float, int, bool)):
        if dimension is None:
            return (value,)
        else:
            return (value,) * dimension
    else:
        if dimension is not None:
            assert len(value) == dimension
        return value


def itemset(arr: np.ndarray, args: int | slice | Sequence[int], item: Any) -> None:
    if arr.shape == ():
        arr[...] = item
        return

    elif isinstance(args, tuple):
        assert len(args) == len(arr.shape)
        arr[args] = item
        return

    elif isinstance(args, int) and len(arr.shape) == 1:
        arr[args] = item
        return

    elif isinstance(args, int):
        assert all(n == 1 for n in arr.shape[1:])
        args = (args,) + (0,) * (len(arr.shape) - 1)
        arr[args] = item
        return

    else:
        raise RuntimeError()


def is_broadcastable(*shapes: tuple[int, ...]) -> bool | tuple[int, ...]:
    if not shapes:
        return True

    # Start with the first shape
    result_shape = shapes[0]

    for shape in shapes[1:]:
        # Check broadcastability between result_shape and the current shape
        for a, b in zip(result_shape[::-1], shape[::-1]):
            if a != 1 and b != 1 and a != b:
                return False
        # Update result_shape to the broadcasted shape
        result_shape = tuple(
            max(a, b) for a, b in zip(result_shape[::-1], shape[::-1])
        )[::-1]

    return True


class CopyMixin:
    _exclude_from_copy: tuple = ()

    @staticmethod
    def _arg_keys(cls):
        parameters = inspect.signature(cls).parameters
        return tuple(
            key
            for key, value in parameters.items()
            if value.kind not in (value.VAR_POSITIONAL, value.VAR_KEYWORD)
        )

    def _copy_kwargs(self, exclude: tuple[str, ...] = (), cls=None) -> dict:
        if cls is None:
            cls = self.__class__

        exclude = self._exclude_from_copy + exclude
        keys = [key for key in self._arg_keys(cls) if key not in exclude]
        kwargs = {key: copy.deepcopy(getattr(self, key)) for key in keys}
        return kwargs

    def copy(self) -> Self:
        """Make a copy."""
        return copy.deepcopy(self)


def _is_same_dask_collection(a, b) -> bool:
    """Whether two dask collections are the same object, the same dask array by
    name or the same delayed value by key (a copy keeps both)."""
    if isinstance(a, Delayed) and isinstance(b, Delayed):
        return a.key == b.key
    return a is b or (
        isinstance(a, da.Array) and isinstance(b, da.Array) and a.name == b.name
    )


class _TooManyIndicesError(RuntimeError):
    """More indices than the indexable axes of an `ArrayObject`, as NumPy gives
    when it converts a list of them."""


class LazyComparisonError(TypeError):
    """`==` met lazy (dask) content that only computing it could decide."""


def _is_integral(value) -> bool:
    """Whether `value` is an integer, or a tuple, list or array of integers."""
    if isinstance(value, (int, np.integer)):
        return True
    if isinstance(value, (tuple, list)):
        return all(_is_integral(item) for item in value)
    # A NumPy dtype only: the `dtype` of a `dask.delayed` value is delayed too,
    # and comparing it raises.
    dtype = getattr(value, "dtype", None)
    return isinstance(dtype, np.dtype) and dtype.kind in ("b", "i", "u")


def _shape(value) -> tuple[int, ...]:
    """The `.shape` of `value`, else `np.shape`, which raises on Metal torch arrays."""
    shape = getattr(value, "shape", None)
    return np.shape(value) if shape is None else tuple(shape)


def safe_equality(a, b, exclude: tuple[str, ...] = ()) -> bool:
    """Whether two objects have the same attributes, except those in `exclude`.

    Numbers, and tuples, lists and arrays of numbers, are equal when their
    shapes and their values are: integers exactly, any other number to the
    default tolerance of `np.allclose`. A list equals a tuple of the same values.
    A list, tuple or dict that `==` does not find equal and that NumPy cannot
    compare whole, such as one holding arrays, delayed values or abTEM objects
    (`EqualityMixin`), is compared item by item by these rules: it equals a list
    or tuple of the same length, or a dict with the same keys, whose items equal
    its own.

    A lazy (dask) attribute decides nothing: comparing its values would run its
    graph, discard the result and let an error from inside the graph escape
    `==`. It is equal when both sides hold the same dask object or the same dask
    array by name, and different when the shapes differ. Any attribute that
    differs makes the objects unequal; otherwise an undecided lazy attribute,
    here or in a nested object, raises `LazyComparisonError` (a `TypeError`),
    which asks for `.compute()`.
    """
    if not isinstance(b, a.__class__):
        return False

    undecided = None
    for key, value in a.__dict__.items():
        if key in exclude:
            continue

        if key not in b.__dict__:
            return False

        equal = values_equal(value, b.__dict__[key])
        if equal is None:
            undecided = undecided or key
        elif not equal:
            return False

    if undecided is not None:
        raise LazyComparisonError(
            f"cannot compare the lazy attribute `{undecided}` of "
            f"{a.__class__.__name__} without computing it: compare computed "
            "objects (.compute() for a lazy array object) instead of lazy ones"
        )
    return True


def _items_equal(value, other) -> Optional[bool]:
    """`values_equal` item by item, for two lists or tuples of the same length or
    two dicts with the same keys; `False` for any other pair."""
    if isinstance(value, dict) and isinstance(other, dict):
        if value.keys() != other.keys():
            return False
        pairs = [(value[key], other[key]) for key in value]
    elif isinstance(value, (list, tuple)) and isinstance(other, (list, tuple)):
        if len(value) != len(other):
            return False
        pairs = list(zip(value, other))
    else:
        return False

    undecided = False
    for item, other_item in pairs:
        equal = values_equal(item, other_item)
        if equal is None:
            undecided = True
        elif not equal:
            return False
    return None if undecided else True


def values_equal(value, other) -> Optional[bool]:
    """Whether two attribute values are equal by the rules of `safe_equality`, or
    `None` when lazy content leaves it undecided."""
    if is_dask_collection(value) or is_dask_collection(other):
        if _is_same_dask_collection(value, other):
            return True
        # A delayed value has no shape: its attributes are delayed too.
        if not isinstance(value, Delayed) and not isinstance(other, Delayed):
            if getattr(value, "shape", None) != getattr(other, "shape", None):
                return False
        return None

    if not isinstance(value, EqualityMixin):
        # Arrays of different shapes differ, decided before the values are
        # compared: a backend can raise its own error for operands that do not
        # broadcast, and one that does broadcast would compare equal.
        shapes = getattr(value, "shape", None), getattr(other, "shape", None)
        if all(isinstance(s, tuple) for s in shapes) and shapes[0] != shapes[1]:
            return False

    try:
        # A held EqualityMixin is compared with its own __eq__, which applies
        # its `_eq_exclude` and any check a subclass adds, and decides every
        # comparison it cannot make itself, so an error it raises is a defect
        # and escapes. Lazy content in a held object is deferred like a lazy
        # attribute. Any other value raises `TypeError` or `ValueError` when
        # `==` cannot reduce its comparison: a list or dict holding arrays or
        # delayed values, which is compared item by item, and arrays on two
        # devices or an ndarray against a list of array objects
        # (`_TooManyIndicesError`, from the `ArrayObject.__getitem__` NumPy
        # calls to convert it), which differ. A `KeyError` escapes.
        equal = value == other
    except LazyComparisonError:
        # `==` on a list or dict stops at its first lazy item: a later item can
        # still differ.
        if isinstance(value, (list, tuple, dict)):
            return _items_equal(value, other)
        return None
    except (TypeError, ValueError, _TooManyIndicesError):
        if isinstance(value, EqualityMixin):
            raise
        return _items_equal(value, other)

    from abtem.core.ensemble import EmptyEnsemble

    if isinstance(value, EmptyEnsemble) and isinstance(other, EmptyEnsemble):
        # Two EmptyEnsembles make this value equal, not the whole object.
        return True

    if not isinstance(value, EqualityMixin):
        # A tolerance is for floating-point round-off; integers (seeds,
        # counts, indices) compare without one. Both comparisons broadcast,
        # so the shapes must match as well: (5,) is not (5, 5).
        compare = (
            np.equal if _is_integral(value) and _is_integral(other) else np.allclose
        )
        try:
            equal = np.all(compare(value, other)) and _shape(value) == _shape(other)
        except (ValueError, TypeError, NotImplementedError, _TooManyIndicesError):
            # NumPy cannot compare the values whole: numbers and arrays in one
            # list (`ValueError`), or a list holding array objects, which it
            # indexes (`_TooManyIndicesError`), or does arithmetic on when they
            # have only ensemble axes (`NotImplementedError`, for another
            # operand). A container `==` did not find equal is compared item by
            # item; any other value keeps the verdict of `==`.
            if isinstance(value, (list, tuple, dict)) and not np.all(equal):
                return _items_equal(value, other)
    # `np.all`, not `equal is False`. The identity test only catches the
    # `False` singleton, and several producers here return something else:
    # ase.Atoms.__eq__ returns numpy.bool_, and `np.False_ is False` is
    # False, so a genuine difference was silently dropped -- two Potentials
    # whose atoms differ by 1.234 A compared EQUAL. A `==` on arrays that
    # np.allclose then failed to reduce leaves an array here too.
    # np.all handles bool, numpy.bool_ and array alike.
    return bool(np.all(equal))


def _get_dims_to_broadcast(
    arr1: np.ndarray | da.core.Array,
    arr2: np.ndarray | da.core.Array,
    match_dims: Optional[tuple[tuple[int, ...], tuple[int, ...]]] = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if match_dims is None:
        match_dims = ((), ())

    assert len(match_dims) == 2
    assert len(match_dims[0]) == len(match_dims[1])

    match_dims = (
        normalize_axes(match_dims[0], arr1.shape),
        normalize_axes(match_dims[1], arr2.shape),
    )

    match_axis1 = [i not in match_dims[0] for i in range(len(arr1.shape))]
    match_axis2 = [i not in match_dims[1] for i in range(len(arr2.shape))]

    last_length = len(match_axis1) + len(match_axis2)
    for _ in range(last_length):
        insert_empty_axis(match_axis1, match_axis2)

        if len(match_axis1) + len(match_axis2) == last_length:
            break

        last_length = len(match_axis1) + len(match_axis2)

    max_len = max(len(match_axis1), len(match_axis2))
    padded_match_axis1 = [None] * (max_len - len(match_axis1)) + match_axis1
    padded_match_axis2 = [None] * (max_len - len(match_axis2)) + match_axis2

    axis1 = tuple(i for i, a in enumerate(padded_match_axis1) if a is None)
    axis2 = tuple(i for i, a in enumerate(padded_match_axis2) if a is None)

    return axis1, axis2


class EqualityMixin:
    #: Attribute names excluded from equality, for lazily-populated derived
    #: state. Such an attribute is a function of things already compared, so
    #: it carries no identity of its own -- but it makes an object stop
    #: comparing equal to an identical one the moment it is populated. Same
    #: reasoning as _DeviceArrayCache.__eq__ in integrals.py, one level up.
    _eq_exclude: tuple[str, ...] = ()

    def __eq__(self, other):
        return safe_equality(self, other, exclude=self._eq_exclude)

    def __ne__(self, other):
        return not self.__eq__(other)


def array_row_intersection(a, b):
    tmp = np.prod(np.swapaxes(a[:, :, None], 1, 2) == b, axis=2)
    return np.sum(np.cumsum(tmp, axis=0) * tmp == 1, axis=1).astype(bool)


def safe_floor_int(n: float, tol: int = 7) -> int:
    return int(np.floor(np.round(n, decimals=tol)))


def safe_ceiling_int(n: float, tol: int = 7) -> int:
    return int(np.ceil(np.round(n, decimals=tol)))


def ensure_list(x):
    return [x] if not isinstance(x, list) else x


def insert_empty_axis(match_axis1, match_axis2):
    for i, (a1, a2) in enumerate(zip(reversed(match_axis1), reversed(match_axis2))):
        if a1 is True and a2 is False:
            match_axis2.insert(len(match_axis2) - i, None)
            break

        if a1 is False and a2 is True:
            match_axis1.insert(len(match_axis1) - i, None)
            break

        if a1 is True and a2 is True:
            match_axis1.insert(len(match_axis1) - i, None)
            break


def normalize_axes(
    axes: tuple[int, ...] | int, shape: tuple[int, ...]
) -> tuple[int, ...]:
    """
    Normalize the axes tuple so that all axes are non-negative.

    Parameters
    ----------
    axes : tuple
        The axes to normalize.
    shape : tuple
        The shape of the array.

    Returns
    -------
    tuple
        The normalized axes tuple.
    """
    ndim = len(shape)

    # Ensure that 'axes' is a tuple
    if not isinstance(axes, tuple):
        axes = (axes,)

    # Normalize negative indices
    normalized_axes = tuple(axis if axis >= 0 else axis + ndim for axis in axes)

    return normalized_axes


@overload
def expand_dims_to_broadcast(
    arr1: np.ndarray,
    arr2: np.ndarray,
    match_dims: Optional[tuple[tuple[int, ...], tuple[int, ...]]] = None,
    broadcast: bool = False,
) -> tuple[np.ndarray, np.ndarray]: ...


@overload
def expand_dims_to_broadcast(
    arr1: da.core.Array,
    arr2: da.core.Array,
    match_dims: Optional[tuple[tuple[int, ...], tuple[int, ...]]] = None,
    broadcast: bool = False,
) -> tuple[da.core.Array, da.core.Array]: ...


def expand_dims_to_broadcast(
    arr1: np.ndarray | da.core.Array,
    arr2: np.ndarray | da.core.Array,
    match_dims: Optional[tuple[tuple[int, ...], tuple[int, ...]]] = None,
    broadcast: bool = False,
) -> tuple[np.ndarray | da.core.Array, np.ndarray | da.core.Array]:
    """
    Expand the dimensions of two arrays to make them broadcastable.

    Parameters
    ----------
    arr1 : numpy.ndarray
        The first array.
    arr2 : numpy.ndarray
        The second array.
    match_dims : list, optional
        A list of two tuples, each containing the dimensions that should match (i.e. not
        be broadcasted) between the two arrays.
    broadcast : bool, optional
        If True, broadcast the arrays to the same shape, otherwise only expand the
        dimensions. Defaults to False.

    Returns
    -------
    tuple
        A tuple containing the expanded arrays.
    """
    xp = get_array_module(arr1)

    axis1, axis2 = _get_dims_to_broadcast(arr1, arr2, match_dims)

    arr1 = xp.expand_dims(arr1, axis=axis1)
    arr2 = xp.expand_dims(arr2, axis=axis2)

    if broadcast:
        s = xp.broadcast_shapes(arr1.shape, arr2.shape)
        arr1 = xp.broadcast_to(arr1, s)
        arr2 = xp.broadcast_to(arr2, s)

    return arr1, arr2


def tuple_range(length: int, offset: int = 0) -> tuple[int, ...]:
    return tuple(range(offset, offset + length))


def interleave(l1: list | tuple, l2: list | tuple) -> list | tuple:
    """Interleave two lists or tuples."""
    return tuple(val for pair in zip(l1, l2) for val in pair)


def flatten_list_of_lists(lst: list[list]) -> list:
    """Flatten a list of lists into a single list."""
    return list(itertools.chain(*lst))


def label_to_index(
    labels: np.ndarray, max_label: Optional[int] = None, min_label: int = 0
):
    """
    Returns a generator that yields indices for each label in the labels array.

    Parameters
    ----------
    labels : numpy.ndarray
        An array of integers.
    max_label : int, optional
        The assumed maximum label in the array. If None, the maximum the array is used.
    min_label : int, optional
        The assumed minimum label in the array. Defaults to 0.
    """
    if max_label is None:
        max_label = np.max(labels)

    xp = get_array_module(labels)
    labels = labels.flatten()
    labels_order = labels.argsort()
    sorted_labels = labels[labels_order]
    indices = xp.arange(0, len(labels) + 1)[labels_order]
    index = xp.arange(min_label, max_label + 1)
    lows = xp.searchsorted(sorted_labels, index, side="left")
    highs = xp.searchsorted(sorted_labels, index, side="right")
    for i, (low, high) in enumerate(zip(lows, highs)):
        yield indices[low:high]


def get_data_path(file: str) -> str:
    this_file = os.path.abspath(os.path.dirname(file))
    return os.path.join(this_file, "data")


def get_dtype(complex: bool = False) -> np.dtype:
    """
    Get the numpy dtype from the config precision setting.

    Parameters
    ----------
    complex : bool, optional
        If True, return a complex dtype. Defaults to False.
    """
    dtype = config.get("precision")

    if dtype == "float32" and complex:
        dtype = np.complex64
    elif dtype == "float32":
        dtype = np.float32
    elif dtype == "float64" and complex:
        dtype = np.complex128
    elif dtype == "float64":
        dtype = np.float64
    else:
        raise RuntimeError(f"Invalid dtype: {dtype}")

    return dtype


def is_scalar(value) -> TypeGuard[float | int | np.floating | np.integer]:
    """
    Check if the value is a float, int, or a NumPy scalar.

    Parameters
    ----------
    value : any
        The value to check.

    Returns
    -------
    bool
        True if the value is a float, int, or a NumPy scalar, False otherwise.
    """
    return isinstance(value, (float, int, np.floating, np.integer))


def _stacklevel_outside_package() -> int:
    """The stack level of the first caller outside the abtem package, skipping
    dataclasses and the ``__init__`` it generates (for ``__post_init__`` warnings)."""
    import dataclasses

    package = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
    dataclasses_file = os.path.abspath(dataclasses.__file__)

    def inside(code) -> bool:
        if code.co_filename == "<string>":
            return code.co_name == "__init__"
        filename = os.path.abspath(code.co_filename)
        return filename.startswith(package) or filename == dataclasses_file

    frame, level = sys._getframe(1), 1
    while frame is not None and inside(frame.f_code):
        frame, level = frame.f_back, level + 1
    return level
