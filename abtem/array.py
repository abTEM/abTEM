"""Module for describing array objects."""

from __future__ import annotations

import copy
import importlib
import json
import numbers
import operator
import os
import warnings
import zipfile
from abc import ABCMeta, abstractmethod
from contextlib import contextmanager, nullcontext
from functools import partial
from numbers import Number
from types import ModuleType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Generator,
    Iterator,
    Optional,
    Self,
    Sequence,
    TypeVar,
    Union,
)

import dask
import dask.array as da
import numpy as np
from dask.array.utils import validate_axis
from dask.diagnostics import Profiler, ProgressBar, ResourceProfiler
from tqdm.dask import TqdmCallback

from abtem._version import __version__
from abtem.core import backend, config
from abtem.core.axes import (
    AxesMetadataList,
    AxisMetadata,
    EnergyAxis,
    LinearAxis,
    OrdinalAxis,
    UnknownAxis,
    _index_ensemble_axis,
    _normalized_axis_weights,
    axis_from_dict,
    axis_to_dict,
)
from abtem.core.backend import (
    asnumpy,
    canonical_device_name,
    check_cupy_is_installed,
    copy_to_device,
    cp,
    device_name_from_array_module,
    ensure_cuda_cluster,
    get_array_module,
    is_gpu_dask_client,
    push_config_to_workers,
)
from abtem.core.chunks import Chunks, iterate_chunk_ranges, validate_chunks
from abtem.core.ensemble import Ensemble, _wrap_with_array, unpack_blockwise_args
from abtem.core.utils import (
    CopyMixin,
    EqualityMixin,
    _TooManyIndicesError,
    get_dtype,
    interleave,
    itemset,
    normalize_axes,
    number_to_tuple,
    safe_equality,
    tuple_range,
)
from abtem.transform import TransformFromFunc

if TYPE_CHECKING:
    from abtem.transform import ArrayObjectTransform


# Optional dependencies, imported on first use by _optional_module rather than
# here: importing them made every `import abtem` slower, whether or not it ever
# exported a TIFF, a HyperSpy signal or a quantem Dataset. A module set here
# (as the tests do with stand-ins) is used as it is.
tifffile: Optional[ModuleType] = None
hs: Optional[ModuleType] = None
em: Optional[ModuleType] = None


def _optional_module(
    attribute: str, name: str, message: str, error: type[Exception] = ImportError
) -> ModuleType:
    """The module `name`, imported once into this module's `attribute`; raises
    `error` with `message` if it is not installed."""
    module = globals()[attribute]
    if module is None:
        try:
            module = importlib.import_module(name)
        except ImportError as import_error:
            raise error(message) from import_error
        globals()[attribute] = module
    return module


ArrayObjectType = TypeVar("ArrayObjectType", bound="ArrayObject")
ArrayObjectTypeAlt = TypeVar("ArrayObjectTypeAlt", bound="ArrayObject")
ArrayItemType = Union[int, slice, list, np.ndarray, None]


def _auto_ensemble_chunks(n_ensemble: int, n_base: int) -> tuple:
    """Chunks that let dask choose the size of the ensemble chunks and keep each
    base array (the grid of a wave function or an image) in one chunk."""
    return ("auto",) * n_ensemble + (-1,) * n_base


def _to_hyperspy_axes_metadata(
    axes_metadata: list[AxisMetadata], shape: int | tuple[int, ...]
):
    hyperspy_axes = []

    if not isinstance(shape, (list, tuple)):
        shape = (shape,)

    for metadata, n in zip(axes_metadata, shape):
        hyperspy_axis = {"size": n, "name": metadata.label}

        if isinstance(metadata, LinearAxis):
            hyperspy_axis["scale"] = metadata.sampling
            hyperspy_axis["offset"] = metadata.offset
            hyperspy_axis["units"] = metadata.units
        elif isinstance(metadata, OrdinalAxis):
            if all(isinstance(value, Number) for value in metadata.values) and (
                all(
                    metadata.values[i] < metadata.values[i + 1]
                    for i in range(len(metadata.values) - 1)
                )
            ):
                hyperspy_axis["axis"] = metadata.values
                hyperspy_axis["units"] = metadata.units
            else:
                warnings.warn(
                    f"Axis ({metadata.label}) not supported by hyperspy, some metadata"
                    f"will be lost."
                )
        else:
            raise RuntimeError()

        hyperspy_axes.append(hyperspy_axis)

    return hyperspy_axes


def _chunk_axes_metadata(
    axes_metadata: list[AxisMetadata], slices: Sequence[slice]
) -> list[AxisMetadata]:
    """The axes metadata of the chunk that `slices` selects along the leading axes;
    the axes after them are kept whole."""
    return [
        axis[slic] if hasattr(axis, "__getitem__") else axis.copy()
        for axis, slic in zip(axes_metadata, slices)
    ] + list(axes_metadata[len(slices) :])


def _extract_blockwise_multi_output(arr: np.ndarray, index: int) -> np.ndarray:
    arr = arr.item()[index]
    return arr


def _inverse_permutation(order: tuple[int, ...]) -> tuple[int, ...]:
    """The permutation that undoes `order`."""
    return tuple(int(i) for i in np.argsort(order))


def _to_natural_order(
    shape: tuple[int, ...], order: tuple[int, ...]
) -> tuple[int, ...]:
    """Undo an `_out_ensemble_source`-style permutation on a declared shape,
    recovering the size each of the first `len(order)` (ensemble) axes would
    have in the array's own natural (undeclared) axis order. Any trailing
    (base) axes beyond that span are untouched."""
    inverse = _inverse_permutation(order)
    return tuple(shape[i] for i in inverse) + shape[len(order) :]


def _transpose_from_ensemble_source(array, order: tuple[int, ...]):
    """The inverse of `_transpose_to_ensemble_source`: permute an array whose
    first `len(order)` axes are in the declared order back into the natural
    order, the one every `_calculate_new_array` returns."""
    if order == tuple(range(len(order))):
        return array
    trailing = tuple(range(len(order), array.ndim))
    return array.transpose(*_inverse_permutation(order), *trailing)


def _multi_energy_axis(array_object: "ArrayObject") -> Optional[int]:
    """The index of the ensemble axis holding more than one energy, if any."""
    for i, axis in enumerate(array_object.ensemble_axes_metadata):
        if isinstance(axis, EnergyAxis) and len(axis.values) > 1:
            return i
    return None


def _contradicting_energy_axis(scalar, axes) -> Optional[EnergyAxis]:
    """The first `EnergyAxis` among `axes` holding an energy other than the scalar
    energy `scalar` (compared to a relative 1e-9, not exactly), or None. A scalar
    that is not a number, such as None, contradicts nothing."""
    if not isinstance(scalar, Number):
        return None
    for axis in axes:
        if isinstance(axis, EnergyAxis) and not np.allclose(
            [float(value) for value in axis.values], float(scalar), rtol=1e-9, atol=0.0
        ):
            return axis
    return None


def _drop_stale_scalar_energy(axes, scalar_holders: Sequence[dict], source: str):
    """Set to None the scalar energy (the "energy" entry of each dict in
    `scalar_holders`) that contradicts an `EnergyAxis` among `axes`, with a warning.

    Files written before an `EnergyAxis` was the one record of the energies of an
    energy ensemble (such as the output of `stack` over energies) kept the scalar
    energy of the first member beside the axis; `ArrayObject` now refuses that
    combination, and the axis is what holds the energies, so loading drops the
    leftover instead of failing."""
    for holder in scalar_holders:
        scalar = holder.get("energy")
        axis = _contradicting_energy_axis(scalar, axes)
        if axis is not None:
            warnings.warn(
                f"{source} holds the scalar energy {scalar} eV beside an EnergyAxis "
                f"with the energies {tuple(axis.values)} eV, a leftover of an older "
                "abTEM version; the scalar energy is ignored and the energies of the "
                "EnergyAxis are used."
            )
            holder["energy"] = None


def _calculate_new_array_per_energy(transform, array_object: "ArrayObject"):
    """`transform._calculate_new_array(array_object)`, evaluated for each energy of
    a multi-energy ensemble on its own when the transform depends on the
    wavelength (`_splits_energy_ensembles`).

    A detector or a multislice run uses one angular sampling and one wavelength
    for the whole array it is given, which is right for one energy only. Each
    energy member is therefore transformed separately and the results are
    restacked where indexing removed the energy axis: after the transform's own
    ensemble axes, among the array object's own axes in their natural order,
    which is the order every `_calculate_new_array` returns. This runs on the
    whole array of an eager call and on every block of a lazy one, whatever
    energies the block holds.
    """
    if not getattr(transform, "_splits_energy_ensembles", False):
        return transform._calculate_new_array(array_object)

    index = _multi_energy_axis(array_object)
    if index is None:
        return transform._calculate_new_array(array_object)

    members = []
    for j in range(array_object.ensemble_shape[index]):
        items = array_object.get_items((slice(None),) * index + (j,))
        members.append(transform._calculate_new_array(array_object.__class__(**items)))

    axis = len(transform.ensemble_shape) + index
    if isinstance(members[0], tuple):
        return tuple(
            get_array_module(outputs[0]).stack(outputs, axis=axis)
            for outputs in zip(*members)
        )
    return get_array_module(members[0]).stack(members, axis=axis)


def _transpose_to_ensemble_source(array, order: tuple[int, ...]):
    """Physically permute an array's first `len(order)` (ensemble) axes into
    the order `_out_ensemble_source` declares (e.g. AnnularDetector/
    SpectralSlitDetector moving scan axes to the end), leaving any trailing
    (base) axes untouched. Works identically for a numpy or dask array."""
    if order == tuple(range(len(order))):
        return array
    trailing = tuple(range(len(order), array.ndim))
    return array.transpose(*order, *trailing)


# Scheduler priority of the tasks that pull each output out of a packed
# multi-output block. A packed block (every detector's output of one multislice
# task, exit waves included) is released only after all of its extracts have
# run. Without a priority, the distributed scheduler can run an extract that
# feeds only a final output long after its block was computed, so the packed
# blocks accumulate; with it, each extract runs as soon as its block exists.
#
# Only a block with several outputs is annotated. Blockwise fusion gives a fused
# layer the maximum priority of its parts, and a block with a single output has
# a single dependent, so the multislice task fuses with its extract and with
# everything downstream of it: annotating it would raise the priority of the
# multislice work itself, and workers would start new multislice tasks before
# combining the results of earlier ones. With several outputs the packed block
# has several dependents and stays a task of its own.
#
# The priority survives graph optimisation only with low-level fusion off, see
# _keep_annotations_guard.
_EXTRACT_PRIORITY = 1


def multi_output_blockwise(
    func: Callable,
    array: da.core.Array,
    chunks: tuple[tuple[int, ...], ...],
    array_axes: tuple[da.core.Array, ...],
    new_axes: tuple[da.core.Array, ...],
    out_metas: tuple,
    drop_axes: tuple[tuple[int, ...], ...],
    new_shapes: tuple[tuple[int, ...], ...],
    **kwargs,
) -> tuple[da.core.Array, ...]:
    assert len(out_metas) == len(drop_axes)

    base_ndim = array.ndim
    new_ndim = sum(len(axis.shape) for axis in new_axes)

    out_ndim = new_ndim + base_ndim
    old_chunks = array.chunks

    assert isinstance(array_axes, tuple)
    assert len(array_axes) == base_ndim
    assert all(len(base_axis.numblocks) == 1 for base_axis in array_axes)
    assert all(
        base_axis.numblocks[0] == len(c) for base_axis, c in zip(array_axes, old_chunks)
    )

    # Pin the positional layout the task function has to reproduce: one axis
    # arg per array dimension, then one arg per new_axes entry.
    kwargs.setdefault("num_array_axes", base_ndim)
    kwargs.setdefault("num_transform_args", len(new_axes))

    out_symbols = tuple(range(out_ndim))
    array_symbols = tuple(range(new_ndim, out_ndim))

    old_axes_symbols = tuple((i,) for i in array_symbols)
    old_axes_args = interleave(array_axes, old_axes_symbols)

    new_axes_args: tuple[da.core.Array | tuple[int, ...], ...] = ()
    current_symbol = 0
    for axis in new_axes:
        new_axes_args += (
            axis,
            tuple(range(current_symbol, current_symbol + len(axis.shape))),
        )
        current_symbol += len(axis.shape)

    out_array = da.blockwise(
        func,
        out_symbols,
        array,
        array_symbols,
        *old_axes_args,
        *new_axes_args,
        align_arrays=False,
        meta=np.array((), dtype=object),
        **kwargs,
    )

    outputs: tuple[da.core.Array, ...] = ()
    for i, (drop_axis, out_meta, new_shape) in enumerate(
        zip(drop_axes, out_metas, new_shapes)
    ):
        if not all(len(out_array.chunks[i]) == 1 for i in drop_axis):
            raise RuntimeError()

        # `new_shape` is in `array`'s own natural axis order here (the
        # caller undoes any declared-output reordering before calling this
        # function -- see apply_transform), matching `chunks`, `drop_axis`
        # and out_array's own axes, none of which are ever reordered by
        # da.blockwise above.
        drop_chunks = []
        for j, (item, ns) in enumerate(zip(chunks, new_shape)):
            if j not in drop_axis:
                if sum(item) != ns:
                    assert len(item) == 1
                    item = (ns,)
                drop_chunks.append(item)
        drop_chunks = tuple(drop_chunks)

        with (
            dask.annotate(priority=_EXTRACT_PRIORITY)
            if len(out_metas) > 1
            else nullcontext()
        ):
            new_output = da.map_blocks(
                _extract_blockwise_multi_output,
                out_array,
                chunks=drop_chunks,
                drop_axis=drop_axis,
                index=i,
                meta=out_meta,
            )
        outputs += (new_output,)
    return outputs


# Codecs (Blosc/zlib) reject a single buffer over 2**31 - 1 bytes. Writing a
# whole array as one zarr chunk -- as this module used to always do -- hits
# that limit for any reasonably large array, especially at float64. Stay well
# under it (also a more sensible chunk size for parallel IO in general) by
# halving the largest axis of the chunk shape until it fits the budget.
_MAX_ZARR_CHUNK_BYTES = 512 * 1024**2


def _json_safe(value):
    """Convert a metadata value into something ``json`` can encode.

    Metadata can carry array-backed values -- an accumulated defocus that was
    computed on the device, for instance -- and both zarr attributes and the
    JSON metadata export run through ``json.dumps``, which understands neither
    a CuPy array nor a Metal one (nor, for that matter, a NumPy scalar). Bring
    anything array-like back to the host and hand over plain Python types.
    """
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    if hasattr(value, "dtype") and hasattr(value, "shape"):
        array = np.asarray(asnumpy(value))
        return array.item() if array.ndim == 0 else array.tolist()

    return value


def _safe_zarr_chunks(
    shape: tuple[int, ...],
    itemsize: int,
    max_bytes: Optional[int] = None,
    n_fixed_trailing_axes: int = 0,
) -> tuple[int, ...]:
    """Pick a chunk shape that stays under ``max_bytes``, preferring to
    shrink leading (ensemble) axes and never touching the trailing
    ``n_fixed_trailing_axes`` (an ArrayObject's ``_base_dims``) unless there
    is no other choice.

    Several of abTEM's own lazy dask operations on measurements (e.g.
    ``interpolate_line``'s ``da.map_blocks(..., drop_axis=...)``) require
    their base/measurement axes to be a single dask chunk -- splitting them
    doesn't raise, it silently produces wrong results (confirmed by direct
    reproduction: a DiffractionPatterns array whose spatial axes were split
    this way, then reloaded lazily, gave an all-zero momentum-resolved
    spectrum while eagerly-computed data from the same file was correct).
    Chunking only the ensemble axes keeps a round-tripped array safe for
    every lazy operation that already assumes whole base-axis chunks,
    matching e.g. ``PotentialArray``'s own ``("auto",) * n + (-1,) *
    _base_dims`` convention elsewhere in this module.
    """
    if max_bytes is None:
        # Read fresh rather than as a default-argument value, so overriding
        # the module-level budget (e.g. in tests) takes effect.
        max_bytes = _MAX_ZARR_CHUNK_BYTES

    chunks = list(shape)

    def nbytes() -> int:
        n = itemsize
        for c in chunks:
            n *= c
        return n

    n_fixed = min(n_fixed_trailing_axes, len(chunks))
    splittable = list(range(len(chunks) - n_fixed))

    while nbytes() > max_bytes and any(chunks[i] > 1 for i in splittable):
        i = max(splittable, key=lambda j: chunks[j])
        chunks[i] = max(1, chunks[i] // 2)

    # Only reached if the base axes are themselves so large that shrinking
    # every ensemble axis to 1 still isn't enough (e.g. a single very large
    # image with little to no ensemble axis to shrink) -- fall back to
    # splitting them too rather than failing outright; this is the one case
    # where the lazy-op hazard described above is genuinely unavoidable.
    while nbytes() > max_bytes and any(c > 1 for c in chunks):
        i = max(range(len(chunks)), key=lambda j: chunks[j])
        chunks[i] = max(1, chunks[i] // 2)

    return tuple(chunks)


def _check_zarr_target(url: str, overwrite: bool) -> None:
    """Refuse to replace anything that is not a zarr store, and a store that the caller
    did not ask to overwrite. Checked before the arrays are computed."""
    if not os.path.exists(url) or (os.path.isdir(url) and not os.listdir(url)):
        return

    markers = ("zarr.json", ".zgroup", ".zarray")
    if os.path.isdir(url):
        names = os.listdir(url)
    elif zipfile.is_zipfile(url):
        with zipfile.ZipFile(url) as file:
            names = file.namelist()
    else:
        names = []

    if not any(marker in names for marker in markers):
        raise FileExistsError(
            f"'{url}' exists and is not a zarr store, so it is not replaced. Give the "
            "location of a new file or an empty directory."
        )
    if not overwrite:
        raise FileExistsError(
            f"The zarr store '{url}' exists. Give overwrite=True to replace it."
        )


class ComputableList(list):
    """A list with methods for conveniently computing its items."""

    def to_zarr(
        self,
        url: str,
        compute: bool = True,
        overwrite: bool = False,
        progress_bar: Optional[bool] = None,
        compression_level: int | None = 4,
        **kwargs: Any,
    ):
        """Write data to a zarr file.

        Parameters
        ----------
        url : str or path
            Location of the data. For Zarr 3 zip stores, use a .zip extension.
            For directory stores, use .zarr extension or a directory path.
        compute : bool
            If true compute immediately; return dask.delayed.Delayed otherwise.
            Note that the returned delayed write nests an ``array.compute()``
            executed under whatever scheduler is active when the caller
            finally computes it -- the multi-GPU bootstrap and the forced
            synchronous GPU scheduler apply only to ``compute=True``. On GPU,
            prefer ``compute=True`` or compute the result before saving.
        overwrite : bool
            If True, an existing zarr store at `url` is replaced. If False (default), it
            raises a `FileExistsError`, as any other existing file, or directory that is
            not empty, always does.
        progress_bar : bool
            Display a progress bar in the terminal or notebook during computation. The
            progress bar is only displayed with a local scheduler.
        compression_level : int or None
            If set (0–9), applies Zstandard compression with Blosc backend at that level.
            Level 0 disables compression. Default is 4, raises ValueError if > 9.
        kwargs :
            Keyword arguments passed to `dask.array.to_zarr`.
        """
        import zarr

        # Validate compression level
        # Based on quantem: https://github.com/electronmicroscopy/quantem
        if compression_level is not None:
            if not (0 <= compression_level <= 9):
                raise ValueError(
                    f"Compression_level must be between 0 and 9 instead of {compression_level}"
                )
            compressors = {
                "name": "blosc",
                "configuration": {
                    "cname": "zstd",
                    "clevel": int(compression_level),
                    "shuffle": "bitshuffle",
                },
            }
        else:
            compressors = None

        # Helper functions for type preservation
        def encode_types(obj):
            """Recursively encode tuples for JSON serialization."""
            if isinstance(obj, tuple):
                return {
                    "_type": "tuple",
                    "_value": [encode_types(item) for item in obj],
                }
            elif isinstance(obj, list):
                return [encode_types(item) for item in obj]
            elif isinstance(obj, dict):
                return {key: encode_types(value) for key, value in obj.items()}

            # --- NumPy scalar handling ---
            elif isinstance(obj, (np.integer,)):
                return int(obj)
            elif isinstance(obj, (np.floating,)):
                return float(obj)
            elif isinstance(obj, (np.bool_,)):
                return bool(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()

            # --- GPU (CuPy) array/scalar handling ---
            elif hasattr(obj, "__cuda_array_interface__"):
                return obj.tolist()

            else:
                return obj

        url = os.fspath(url)
        _check_zarr_target(url, overwrite)

        # Determine if this is a zip file
        is_zip = url.endswith(".zip")

        arrays_to_write = []
        metadata_list = []
        base_dims_by_index = {}

        for i, has_array in enumerate(self):
            has_array = has_array.ensure_lazy()
            array = has_array.copy_to_device("cpu").array

            metadata_dict = has_array._metadata_to_dict()

            packed_kwargs = has_array._pack_kwargs(
                has_array._copy_kwargs(exclude=("array",))
            )

            metadata_dict["kwargs"] = packed_kwargs

            metadata_dict = encode_types(metadata_dict)

            arrays_to_write.append((i, array))
            metadata_list.append({f"metadata{i}": metadata_dict})
            base_dims_by_index[i] = has_array._base_dims

        if is_zip:
            # Use ZipStore for .zip files
            def write_to_zipstore(
                computed_arrays,
                url,
                metadata_list,
                overwrite,
                compressors=compressors,
            ):

                if overwrite and os.path.exists(url):
                    os.remove(url)

                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="Duplicate name:.*zarr.json",
                        category=UserWarning,
                    )

                    store = zarr.storage.ZipStore(url, mode="w")

                    try:
                        root = zarr.group(store=store, overwrite=True)

                        for metadata_dict in metadata_list:
                            for key, value in metadata_dict.items():
                                root.attrs[key] = _json_safe(value)

                        for i, computed_array in computed_arrays:
                            root.create_array(
                                name=f"array{i}",
                                data=asnumpy(computed_array),
                                chunks=_safe_zarr_chunks(
                                    computed_array.shape,
                                    computed_array.dtype.itemsize,
                                    n_fixed_trailing_axes=base_dims_by_index[i],
                                ),
                                overwrite=True,
                                compressors=compressors,
                            )
                    except BaseException:
                        # A failed write (e.g. a chunk still over a codec's
                        # buffer limit) can leave a .zip with valid-looking
                        # metadata (shape/dtype/chunks) but no actual chunk
                        # data -- silently readable later as all zeros
                        # (zarr's fill_value for a declared-but-missing
                        # chunk) instead of raising again. Don't leave that
                        # behind.
                        store.close()
                        if os.path.exists(url):
                            os.remove(url)
                        raise
                    else:
                        store.close()

                return url

            write_func = write_to_zipstore

        else:
            # Use directory store for non-.zip files
            def write_to_directory(computed_arrays, url, metadata_list, overwrite):
                import shutil

                if overwrite and os.path.exists(url):
                    shutil.rmtree(url)

                root = zarr.open(url, mode="w")

                def _close():
                    store = getattr(root, "store", None)
                    if store is not None:
                        close_fn = getattr(store, "close", None)
                        if callable(close_fn):
                            close_fn()

                try:
                    for metadata_dict in metadata_list:
                        for key, value in metadata_dict.items():
                            root.attrs[key] = _json_safe(value)

                    for i, computed_array in computed_arrays:
                        root.create_array(
                            name=f"array{i}",
                            data=asnumpy(computed_array),
                            chunks=_safe_zarr_chunks(
                                computed_array.shape,
                                computed_array.dtype.itemsize,
                                n_fixed_trailing_axes=base_dims_by_index[i],
                            ),
                            overwrite=True,
                        )
                except BaseException:
                    # See the matching comment in write_to_zipstore: don't
                    # leave a partially-written store with valid-looking
                    # metadata but missing/incomplete chunk data.
                    _close()
                    if os.path.exists(url):
                        shutil.rmtree(url)
                    raise
                else:
                    _close()

                return url

            write_func = write_to_directory

        if not compute:
            # The arrays are computed later, inside a task on the client's
            # workers, which must then hold the configuration of this call.
            _push_config_to_active_client()
            delayed_arrays = [
                (i, dask.delayed(array.compute)()) for i, array in arrays_to_write
            ]
            return dask.delayed(write_func)(
                delayed_arrays, url, metadata_list, overwrite
            )

        # Compute the arrays first -- resolving the GPU execution context the
        # same way as ArrayObject.compute, so the opt-in multi-GPU cluster
        # (``dask.multi-gpu``) is started on this path too -- then write the
        # gathered results eagerly. Writing through a delayed task that itself
        # calls array.compute() would nest a compute inside a scheduler task:
        # the synchronous scheduler then needs a global config override to
        # reach the nested call, and under a distributed client the nested
        # compute would run on the local scheduler inside a single worker,
        # serializing the whole computation onto one GPU.
        is_gpu = config.get("device") == "gpu" or any(
            _is_gpu_array_object(obj) for obj in self
        )
        is_mps = canonical_device_name(config.get("device")) == "mps" or any(
            _is_mps_array_object(obj) for obj in self
        )
        _push_config_to_active_client()

        if is_gpu:
            kwargs = _resolve_gpu_scheduler(dict(kwargs))
        elif is_mps:
            kwargs = _resolve_mps_scheduler(dict(kwargs))

        arrays = [array for _, array in arrays_to_write]
        with _nested_compute_guard(kwargs), _keep_annotations_guard(
            arrays, kwargs
        ), _compute_context(
            progress_bar, profiler=False, resource_profiler=False
        ) as (_, profiler, resource_profiler):
            arrays = dask.compute(arrays, **kwargs)[0]

        output = write_func(
            [(i, array) for (i, _), array in zip(arrays_to_write, arrays)],
            url,
            metadata_list,
            overwrite,
        )

        profilers = tuple(p for p in (profiler, resource_profiler) if p is not None)
        if profilers:
            return output, profilers
        else:
            return output

    def compute(self, **kwargs) -> list[ArrayObject] | tuple[list[ArrayObject], tuple]:
        """Turn a list of lazy ArrayObjects object into the in-memory equivalents.

        kwargs :
            Keyword arguments passed to `ArrayObject.compute`.
        """

        output, profilers = _compute(self, **kwargs)

        if profilers:
            return output, profilers

        return output


def _get_progress_bar(
    progress_bar: Optional[bool] = None,
) -> Union[ProgressBar, TqdmCallback, nullcontext]:
    if progress_bar is None:
        progress_bar = config.get("diagnostics.progress_bar")

    progress_bar_obj: Union[ProgressBar, TqdmCallback, nullcontext]

    if progress_bar:
        if progress_bar == "tqdm":
            progress_bar_obj = TqdmCallback(desc="tasks", delay=0.5)
        else:
            progress_bar_obj = ProgressBar()
    else:
        progress_bar_obj = nullcontext()

    return progress_bar_obj


@contextmanager
def _compute_context(
    progress_bar: Optional[bool] = None,
    profiler: int = False,
    resource_profiler: int = False,
) -> Generator[tuple[Any, Any, Any], None, None]:
    progress_bar_ctx = _get_progress_bar(progress_bar)
    profiler_ctx: Union[Profiler, nullcontext]
    resource_profiler_ctx: Union[ResourceProfiler, nullcontext]

    if profiler:
        profiler_ctx = Profiler()
    else:
        profiler_ctx = nullcontext()

    if resource_profiler:
        resource_profiler_ctx = ResourceProfiler()
    else:
        resource_profiler_ctx = nullcontext()

    with (
        progress_bar_ctx as progress_bar_ctx1,
        profiler_ctx as profiler_ctx1,
        resource_profiler_ctx as resource_profiler_ctx1,
    ):
        yield progress_bar_ctx1, profiler_ctx1, resource_profiler_ctx1


def _mark_device_work(array, device: str):
    """Record on the layer that produced a dask array that its tasks run their
    computation on ``device``.

    A task that returns host objects (the measurements of a whole S-matrix
    ensemble member) has a NumPy ``chunk_type`` although it does the work on the
    device. The mark is in the layer's ``collection_annotations``, so the graph
    of every array derived from this one keeps it. The S-matrix scans mark their
    assembled arrays once, in ``_finalize_lazy_measurements``. Any other producer
    of device-held lazy results whose graph carries no typed layer (object or
    host-NumPy meta) must call this on each such array. A device of ``None`` (the
    producer follows the global configuration) marks nothing that a computation
    reads: the scheduler choice then comes from ``config["device"]``.
    """
    array.dask.layers[array.name].collection_annotations["device"] = device


def _graph_holds_work_on(obj, device: str, array_type) -> bool:
    """Whether the graph of a lazy array object has a layer of ``array_type``
    chunks or a layer marked as running on ``device``.

    dask records the chunk type of every array layer it creates in the layer's
    ``collection_annotations``, and the graph of an array derived from another
    keeps the other's layers. Device work upstream therefore stays visible in a
    result held on the CPU (a detector's ``to_cpu=True``), whichever method
    rebuilt that result.
    """
    if not getattr(obj, "is_lazy", False):
        return False
    chunk_type = None if array_type is None else dask.utils.typename(array_type)
    layers = getattr(obj.array.__dask_graph__(), "layers", {})
    annotations = (
        getattr(layer, "collection_annotations", None) or {}
        for layer in layers.values()
    )
    return any(
        annotation.get("device") == device
        or (chunk_type is not None and annotation.get("chunk_type") == chunk_type)
        for annotation in annotations
    )


def _is_gpu_array_object(obj) -> bool:
    """Return True if obj's computation involves GPU (CuPy) arrays: obj is
    labelled or stored on the GPU, or its graph has CuPy chunks or tasks marked
    as running on the GPU."""
    return (hasattr(obj, "device") and obj.device == "gpu") or _graph_holds_work_on(
        obj, "gpu", None if cp is None else cp.ndarray
    )


def _is_mps_array_object(obj) -> bool:
    """Return True if obj's computation involves Metal (MPS) arrays: obj is
    labelled or stored on Metal, or its graph has Metal chunks or tasks marked as
    running on Metal."""
    return (hasattr(obj, "device") and obj.device == "mps") or _graph_holds_work_on(
        obj, "mps", backend.TorchNDArray
    )


def _resolve_mps_scheduler(kwargs: dict) -> dict:
    """Resolve the dask scheduler for a Metal computation.

    A process holds a single Metal context, and PyTorch's MPS backend aborts
    the process when several of dask's threaded-scheduler workers drive it at
    once -- the same constraint that rules out the threaded scheduler for CuPy
    in ``_resolve_gpu_scheduler``, and resolved the same way: a running
    distributed client whose workers are each single-threaded is left in
    charge, since the caller started it to run the computation, and anything
    else gets the synchronous scheduler. (In-process workers then share the
    one context, which the backend's own lock serializes.)

    Parameters
    ----------
    kwargs : dict
        Keyword arguments destined for ``dask.compute``. A ``scheduler`` key
        set by the caller is always respected.

    Returns
    -------
    dict
        The keyword arguments, with ``scheduler="synchronous"`` injected when
        no suitable client is available.
    """
    if "scheduler" in kwargs:
        return kwargs

    client = _active_client()
    if is_gpu_dask_client(client):
        push_config_to_workers(client)
    else:
        kwargs["scheduler"] = "synchronous"

    return kwargs


def _resolve_gpu_scheduler(kwargs: dict) -> dict:
    """Resolve the dask scheduler for a GPU computation.

    Starts the opt-in multi-GPU cluster (``dask.multi-gpu``) when more than one
    GPU is visible and no client or explicit scheduler is already in charge.
    When no suitable single-threaded dask-cuda client ends up handling the
    computation, the synchronous scheduler is selected instead: the threaded
    scheduler and multi-threaded workers share a single CUDA context per
    process, which cannot be used with CuPy, and concurrent tasks would load
    multiple potential/wave chunks into a single GPU's memory at once.

    Parameters
    ----------
    kwargs : dict
        Keyword arguments destined for ``dask.compute``. A ``scheduler`` key
        set by the caller is always respected.

    Returns
    -------
    dict
        The keyword arguments, with ``scheduler="synchronous"`` injected when
        no suitable client is available.
    """
    check_cupy_is_installed()

    client = _active_client()

    multi_gpu = config.get("dask.multi-gpu", False)

    # Start a dask-cuda cluster spanning all visible GPUs when multi-GPU is
    # enabled, no client is already handling the computation, and the user has
    # not explicitly requested a scheduler.
    if client is None and "scheduler" not in kwargs and multi_gpu:
        if cp.cuda.runtime.getDeviceCount() > 1:
            client = ensure_cuda_cluster()
        else:
            warnings.warn(
                "dask.multi-gpu is enabled but only one GPU is visible; "
                "computing on a single GPU with the synchronous scheduler.",
                UserWarning,
            )

    if not is_gpu_dask_client(client) and "scheduler" not in kwargs:
        if client is not None and multi_gpu:
            warnings.warn(
                "dask.multi-gpu is enabled but the active dask client is not a "
                "single-threaded one-worker-per-GPU (dask-cuda) client; "
                "falling back to the synchronous scheduler on a single GPU.",
                UserWarning,
            )
        kwargs["scheduler"] = "synchronous"

    if is_gpu_dask_client(client):
        push_config_to_workers(client)

    return kwargs


@contextmanager
def _nested_compute_guard(kwargs: dict):
    """Extend a forced synchronous scheduler to nested computes.

    Passing ``scheduler="synchronous"`` to ``dask.compute`` governs only that
    call's graph. A task body may itself call ``.compute()`` -- e.g.
    ``CrystalPotential.generate_slices`` pooling a lazy multi-configuration
    ``potential_unit`` -- and a nested compute reads the process-wide default
    scheduler: the threaded one, which must not execute CuPy tasks
    concurrently. Mirror the forced choice into the dask configuration for the
    duration of the outer compute. When no scheduler is forced (a distributed
    client is in charge, or the caller chose one), the configuration is left
    alone so client routing is unaffected.
    """
    if kwargs.get("scheduler") == "synchronous":
        with dask.config.set(scheduler="synchronous"):
            yield
    else:
        yield


def _active_client():
    """The active distributed client, or None when there is none or distributed
    is not installed."""
    try:
        from distributed import get_client

        return get_client()
    except (ImportError, ValueError):
        return None


_LOCAL_SCHEDULER_WARNING = (
    "Running on a single-machine scheduler when a distributed client"
)


def _runs_on_distributed_client(arrays: list, kwargs: dict) -> bool:
    """Whether ``dask.compute(*arrays, **kwargs)`` would run on a distributed
    client: an active default client, or one named by ``scheduler`` (the client
    itself, its ``get``, or ``"distributed"``), unless a local scheduler is named
    by ``scheduler`` or the ``scheduler`` configuration. ``arrays`` must all be
    dask collections."""
    try:
        from distributed import Client
    except ImportError:
        return False

    with warnings.catch_warnings():
        # Only asks which scheduler would run, but older dask (e.g. 2025.3) warns
        # whenever a local scheduler is named while a client is active.
        warnings.filterwarnings(
            "ignore", message=_LOCAL_SCHEDULER_WARNING, category=UserWarning
        )
        scheduler = dask.base.get_scheduler(
            scheduler=kwargs.get("scheduler"), collections=arrays
        )
    return isinstance(getattr(scheduler, "__self__", None), Client)


def _has_annotated_layer(arrays: list) -> bool:
    """Whether any of the arrays' graphs has a layer with dask annotations.
    ``arrays`` must all be dask collections."""
    for array in arrays:
        layers = getattr(array.__dask_graph__(), "layers", {})
        if any(getattr(layer, "annotations", None) for layer in layers.values()):
            return True
    return False


@contextmanager
def _keep_annotations_guard(arrays: list, kwargs: dict):
    """Keep dask annotations through graph optimisation when a distributed
    client runs the compute.

    dask's low-level task fusion (``optimization.fuse.active``, on by default
    for arrays) discards layer annotations, so the priority that
    multi_output_blockwise gives its extract tasks would not reach the
    scheduler. Blockwise fusion keeps and merges annotations and stays on.
    Only the distributed scheduler reads annotations, so low-level fusion is
    switched off only while a distributed client runs a graph that carries
    annotations; a local scheduler (named by ``scheduler`` or by the
    ``scheduler`` configuration, e.g. the synchronous one forced on a single
    GPU), a graph without annotations, and an explicit
    ``optimization.fuse.active`` setting are left alone.

    Only computes through abTEM's own ``compute`` and ``ComputableList``
    (``compute`` and ``to_zarr``) pass through this guard. A graph computed any
    other way -- ``dask.compute(measurement.array)``, ``client.compute``,
    ``to_zarr(..., compute=False)``, ``to_tiff`` of a lazy array -- runs with
    dask's default fusion, which drops the extract priority.

    Items that are already computed (a ``ComputableList`` may mix them with lazy
    ones) are passed through by ``dask.compute`` unchanged and play no part here.
    """
    lazy = [array for array in arrays if dask.is_dask_collection(array)]
    if (
        dask.config.get("optimization.fuse.active", None) is not None
        or not _has_annotated_layer(lazy)
        or not _runs_on_distributed_client(lazy, kwargs)
    ):
        yield
        return

    with dask.config.set(
        {"optimization.fuse.active": False, "optimization.annotations.fuse": False}
    ):
        yield


def _push_config_to_active_client():
    """Mirror the configuration onto an active distributed client's workers.

    The silently-defaulted-configuration bug is not specific to the multi-GPU
    cluster: any distributed client (a CPU LocalCluster, a SLURMCluster, ...)
    executes tasks in worker processes that never saw the client's
    ``abtem.config.set``. Deduplicated inside push_config_to_workers, so
    calling this on every dispatch is cheap.
    """
    client = _active_client()
    if client is None:
        return
    push_config_to_workers(client)


def _compute(
    array_objects: list[ArrayObjectType],
    progress_bar: Optional[bool] = None,
    profiler: bool = False,
    resource_profiler: bool = False,
    **kwargs,
) -> tuple[list[ArrayObjectType], tuple]:
    is_gpu = config.get("device") == "gpu" or any(
        _is_gpu_array_object(obj) for obj in array_objects
    )
    is_mps = canonical_device_name(config.get("device")) == "mps" or any(
        _is_mps_array_object(obj) for obj in array_objects
    )

    _push_config_to_active_client()

    if is_gpu:
        kwargs = _resolve_gpu_scheduler(kwargs)
    elif is_mps:
        kwargs = _resolve_mps_scheduler(kwargs)

    arrays = [wrapper.array for wrapper in array_objects]
    with _nested_compute_guard(kwargs), _keep_annotations_guard(
        arrays, kwargs
    ), _compute_context(
        progress_bar, profiler=profiler, resource_profiler=resource_profiler
    ) as (_, profiler, resource_profiler):
        arrays = dask.compute(arrays, **kwargs)[0]

    for array, wrapper in zip(arrays, array_objects):
        wrapper._replace_array(array)

    profilers = tuple(p for p in (profiler, resource_profiler) if p is not None)

    return array_objects, profilers


def validate_lazy(lazy: Optional[bool]) -> bool:
    """
    Validate the lazy argument.

    Parameters
    ----------
    lazy : bool or None
        If None, return the default value from the configuration. If a boolean, return
        the value.

    Returns
    -------
    lazy : bool
        The validated value of lazy.
    """
    if lazy is None:
        return config.get("dask.lazy")
    elif not isinstance(lazy, bool):
        raise ValueError("lazy must be a boolean")

    return lazy


def _validate_array_items(
    items: ArrayItemType | tuple[ArrayItemType, ...],
    shape: tuple[int, ...],
    keepdims: bool = False,
) -> tuple[ArrayItemType, ...]:
    if isinstance(items, (int, slice, type(None), list, np.ndarray)):
        items = (items,)

    elif not isinstance(items, tuple):
        raise NotImplementedError(
            (
                "Indices must be integers or slices or a tuple of integers or"
                f" slices or None, not {type(items).__name__}."
            )
        )

    if any(isinstance(item, (type(...),)) for item in items):
        raise NotImplementedError

    if len(tuple(item for item in items if item is not None)) > len(shape):
        raise _TooManyIndicesError("too many indices for array")

    if keepdims:
        lengths = iter(shape)
        items = tuple(_keep_dimension(item, lengths) for item in items)

    return items


def _keep_dimension(item: ArrayItemType, lengths: Iterator[int]) -> ArrayItemType:
    """The slice of length one selecting the integer `item` of the axis whose length
    `lengths` yields next. `None` indexes no axis."""
    if item is None:
        return item

    length = next(lengths)
    if isinstance(item, (int, np.integer)):
        i = range(length)[item]
        return slice(i, i + 1)

    return item


class ArrayObject(Ensemble, EqualityMixin, CopyMixin, metaclass=ABCMeta):
    """A base class for simulation objects described by an array and associated
    metadata.

    Parameters
    ----------
    array : ndarray
        Array representing the array object.
    ensemble_axes_metadata : list of AxesMetadata
        Axis metadata for each ensemble axis. The axis metadata must be compatible with
        the shape of the array.
    metadata : dict
        A dictionary defining wave function metadata. All items will be added to the
        metadata of measurements derived from the waves.
    """

    _base_dims: int

    def __init__(
        self,
        array: np.ndarray | da.core.Array,
        ensemble_axes_metadata: list[AxisMetadata] | None = None,
        metadata: dict | None = None,
        **kwargs,
    ):
        if ensemble_axes_metadata is None:
            ensemble_axes_metadata = []

        if metadata is None:
            metadata = {}

        self._array = array
        self._ensemble_axes_metadata = ensemble_axes_metadata
        self._metadata = metadata

        if len(array.shape) < self._base_dims:
            raise RuntimeError(
                f"{self.__class__.__name__} must be {self._base_dims}D or greater, not "
                f"{len(array.shape)}D"
            )

        self._check_axes_metadata()
        self._check_energy_matches_energy_axes()

        super().__init__(**kwargs)

    @property
    def base_dims(self) -> int:
        """Number of base dimensions."""
        return self._base_dims

    @property
    def ensemble_dims(self) -> int:
        """Number of ensemble dimensions."""
        return len(self.shape) - self.base_dims

    @property
    def base_axes_metadata(self) -> list[AxisMetadata]:
        return [UnknownAxis() for _ in range(self._base_dims)]

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the underlying array."""
        return self.array.shape

    @property
    def base_shape(self) -> tuple[int, ...]:
        """Shape of the base axes of the underlying array."""
        return self.shape[self.ensemble_dims :]

    @property
    def ensemble_shape(self) -> tuple[int, ...]:
        """Shape of the ensemble axes of the underlying array."""
        return self.shape[: self.ensemble_dims]

    @property
    def ensemble_axes_metadata(self) -> list[AxisMetadata]:
        """List of AxisMetadata of the ensemble axes."""
        return self._ensemble_axes_metadata

    @property
    def axes_metadata(self) -> AxesMetadataList:
        """List of AxisMetadata."""
        return AxesMetadataList(
            self.ensemble_axes_metadata + self.base_axes_metadata, self.shape
        )

    def _check_axes_metadata(self) -> None:
        if len(self.shape) != len(self.axes_metadata):
            raise RuntimeError(
                f"number of array dimensions ({len(self.shape)}) does not match number"
                f"of axis metadata items ({len(self.axes_metadata)})"
            )

        for n, axis in zip(self.shape, self.axes_metadata):
            if isinstance(axis, OrdinalAxis) and len(axis) != n:
                raise RuntimeError(
                    f"number of values for ordinal axis ({len(axis)}), does not match"
                    f"size of dimension ({n})"
                )

    def _check_energy_matches_energy_axes(self) -> None:
        """Refuse a scalar energy that is not the energy of every member of an
        `EnergyAxis`. The axis is the one record of the energies of an energy
        ensemble, which leaves its scalar energy (`accelerator.energy` and
        `metadata["energy"]`) unset, as a probe built with several energies does;
        a scalar energy beside the axis would be read as the energy of every
        member."""
        accelerator = getattr(self, "_accelerator", None)
        scalars = {
            "energy": None if accelerator is None else accelerator.energy,
            'metadata["energy"]': self._metadata.get("energy"),
        }
        for name, scalar in scalars.items():
            axis = _contradicting_energy_axis(scalar, self._ensemble_axes_metadata)
            if axis is not None:
                raise ValueError(
                    f"{name}={scalar} eV contradicts the EnergyAxis with the "
                    f"energies {tuple(axis.values)} eV of this "
                    f"{self.__class__.__name__}; the axis carries the energy "
                    "of each member, leave the scalar energy unset (None). When "
                    "reading a file written by an older abTEM version, load it "
                    "with abtem.from_zarr, which drops such a leftover scalar "
                    "energy."
                )

    def _is_base_axis(self, axis: int | tuple[int, ...]) -> bool:
        axis = number_to_tuple(axis)
        base_axes = tuple(range(len(self.ensemble_shape), len(self.shape)))
        return len(set(axis).intersection(base_axes)) > 0

    def apply_func(self, func: Callable, **kwargs) -> Self:
        """Apply a function to the array of the array object; the metadata is not
        changed.

        The function is called with the array object as its first argument and returns
        the new array, of the same shape and dtype. For a lazy array object it is
        applied lazily, block by block: each call then receives an eager array object
        that holds one block, with the ensemble axes metadata of that block.

        Parameters
        ----------
        func : callable
            Function taking the array object as its first argument and returning the
            new array.
        kwargs :
            Additional keyword arguments passed to the function.

        Returns
        -------
        array_object : ArrayObject or subclass of ArrayObject
            The array object with the new array.
        """
        transform = TransformFromFunc(func, func_kwargs=kwargs)
        return transform.apply(self)

    def get_from_metadata(self, name: str, broadcastable: bool = False):
        axes_metadata_index = None
        data = None
        for i, (n, axis) in enumerate(zip(self.shape, self.ensemble_axes_metadata)):
            if axis.label == name:
                data = axis.coordinates(n)
                axes_metadata_index = i

        if axes_metadata_index is not None and broadcastable:
            return np.array(data)[
                (
                    *((None,) * axes_metadata_index),
                    slice(None),
                    *((None,) * (len(self.ensemble_shape) - 1 - axes_metadata_index)),
                )
            ]
        elif axes_metadata_index is not None:
            if name in self.metadata.keys():
                raise RuntimeError(
                    f"Could not resolve metadata for {name}, found in both ensemble"
                    "axes metadata and metadata"
                )

            return data
        else:
            try:
                return self.metadata[name]
            except KeyError as exc:
                raise RuntimeError(f"Could not resolve metadata for {name}") from exc

    @classmethod
    @abstractmethod
    def from_array_and_metadata(
        cls,
        array: np.ndarray | da.core.Array,
        axes_metadata: list[AxisMetadata],
        metadata: dict,
    ) -> Self:
        """Creates array object from a given array and metadata.

        A class that cannot rebuild itself from the array, the axes metadata and
        the metadata raises `NotImplementedError`; `from_zarr` then rebuilds it
        from its stored constructor kwargs.

        Parameters
        ----------
        array : ndarray
            Array defining the array object.
        axes_metadata : list of AxesMetadata
            Axis metadata for each axis. The axis metadata must be compatible with the
            shape of the array.
        metadata :
            A dictionary defining the metadata of the array object.

        Returns
        -------
        array_object : ArrayObject or subclass of ArrayObject
            The array object.
        """

    def rechunk(self, chunks: Chunks, **kwargs) -> ArrayObject:
        """Rechunk dask array.

        chunks : int or tuple or str
            How to rechunk the array. See `dask.array.rechunk`.
        kwargs :
            Additional keyword arguments passes to `dask.array.rechunk`.
        """

        if not self.is_lazy:
            raise RuntimeError("cannot rechunk non-lazy array object")

        if isinstance(chunks, tuple) and len(chunks) < len(self.shape):
            chunks = chunks + ("auto",) * max((self.ensemble_dims - len(chunks), 0))
            chunks = chunks + (-1,) * max((len(self.shape) - len(chunks), 0))

        array = self._lazy_array.rechunk(chunks=chunks, **kwargs)
        # by keyword: not every subclass takes the array as its first argument
        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["array"] = array
        return self.__class__(**kwargs)

    @property
    def metadata(self) -> dict:
        """Metadata stored as a dictionary."""
        return self._metadata

    def __len__(self) -> int:
        return len(self.array)

    @property
    def array(self) -> np.ndarray | da.core.Array:
        """Underlying array describing the array object."""
        return self._array

    @array.setter
    def array(self, array: np.ndarray | da.core.Array):
        """Set underlying array describing the array object."""
        if not array.shape == self.shape:
            raise ValueError("Shape of array must match shape of object.")

        if not array.dtype == self.dtype:
            raise ValueError("Datatype of array must match datatype of object.")

        if self.is_lazy != isinstance(array, da.core.Array):
            raise ValueError("Type of array must match type of object.")

        self._replace_array(array)

    def _replace_array(self, array: np.ndarray | da.core.Array):
        """Replace the array in place; `compute` and the `array` setter go through
        here. A subclass that derives state from the array in `__init__` overrides
        this to derive it again from the new array."""
        self._array = array

    @property
    def _lazy_array(self) -> da.core.Array:
        """Underlying lazy array describing the array object."""
        if not self.is_lazy:
            raise RuntimeError("array object is not lazy")
        assert isinstance(self.array, da.core.Array)
        return self.array

    @property
    def _eager_array(self) -> np.ndarray:
        """Underlying eager array describing the array object."""
        if self.is_lazy:
            raise RuntimeError("array object is lazy")
        assert not isinstance(self.array, da.core.Array)
        return self.array

    @property
    def dtype(self) -> np.dtype:
        """Datatype of array."""
        return self._array.dtype

    @property
    def device(self) -> str:
        """The device where the array is stored."""
        # _device may be set explicitly (e.g. for CPU-resident measurements that
        # were produced by GPU computation) following the WavesBuilder convention.
        if hasattr(self, "_device"):
            return self._device
        return device_name_from_array_module(get_array_module(self.array))

    @property
    def is_lazy(self) -> bool:
        """True if array is lazy."""
        return isinstance(self.array, da.core.Array)

    @classmethod
    def _to_delayed_func(cls, array, **kwargs):
        kwargs["array"] = array
        return cls(**kwargs)

    @property
    def is_complex(self) -> bool:
        """True if array is complex."""
        return np.iscomplexobj(self.array)

    def _check_is_compatible(self, other: ArrayObject):
        if not isinstance(other, self.__class__):
            raise RuntimeError(
                f"incompatible types ({self.__class__} != {other.__class__})"
            )

    def mean(
        self,
        axis: Optional[int | tuple[int, ...]] = None,
        keepdims: bool = False,
        split_every: int = 2,
    ) -> Self:
        """Mean of array object over one or more axes. Only ensemble axes can be
        reduced.

        Parameters
        ----------
        axis : int or tuple of ints, optional
            Axis or axes along which a means are calculated. The default is to compute
            the mean of the flattened array. If this is a tuple of ints, the mean is
            calculated over multiple axes. The indicated axes must be ensemble axes.
        keepdims : bool, optional
            If True, the reduced axes are left in the result as dimensions with size
            one. Default is False.
        split_every : int
            Only used for lazy arrays. See `dask.array.reductions`.

        Returns
        -------
        reduced_array : ArrayObject or subclass of ArrayObject
            The reduced array object.
        """
        self._warn_if_weighted_axes(axis, "mean")
        return self._reduction(
            "mean", axes=axis, keepdims=keepdims, split_every=split_every
        )

    def sum(
        self,
        axis: Optional[int | tuple[int, ...]] = None,
        keepdims: bool = False,
        split_every: int = 2,
    ) -> ArrayObject:
        """Sum of array object over one or more axes. Only ensemble axes can be reduced.

        Parameters
        ----------
        axis : int or tuple of ints, optional
            Axis or axes along which a sums are performed. The default is to compute the
            mean of the flattened array. If this is a tuple of ints, the sum is
            performed over multiple axes. The indicated axes must be ensemble axes.
        keepdims : bool, optional
            If True, the reduced axes are left in the result as dimensions with size
            one. Default is False.
        split_every : int
            Only used for lazy arrays. See `dask.array.reductions`.

        Returns
        -------
        reduced_array : ArrayObject or subclass of ArrayObject
            The reduced array object.
        """
        self._warn_if_weighted_axes(axis, "sum")
        return self._reduction(
            "sum", axes=axis, keepdims=keepdims, split_every=split_every
        )

    def std(
        self,
        axis: Optional[int | tuple[int, ...]] = None,
        keepdims: bool = False,
        split_every: int = 2,
    ) -> ArrayObject:
        """Standard deviation of array object over one or more axes. Only ensemble axes
        can be reduced.

        Parameters
        ----------
        axis : int or tuple of ints, optional
            Axis or axes along which a standard deviations are calculated. The default
            is to compute the mean of the flattened array. If this is a tuple of ints,
            the standard deviations are calculated over multiple axes.
            The indicated axes must be ensemble axes.
        keepdims : bool, optional
            If True, the reduced axes are left in the result as dimensions with size
            one. Default is False.
        split_every : int
            Only used for lazy arrays. See `dask.array.reductions`.

        Returns
        -------
        reduced_array : ArrayObject or subclass of ArrayObject
            The reduced array object.
        """
        return self._reduction(
            "std", axes=axis, keepdims=keepdims, split_every=split_every
        )

    def min(
        self,
        axis: Optional[int | tuple[int, ...]] = None,
        keepdims: bool = False,
        split_every: int = 2,
    ) -> ArrayObject:
        """Minmimum of array object over one or more axes. Only ensemble axes can be
        reduced.

        Parameters
        ----------
        axis : int or tuple of ints, optional
            Axis or axes along which a minima are calculated. The default is to compute
            the mean of the flattened array. If this is a tuple of ints, the minima are
            calculated over multiple axes. The indicated axes must be ensemble axes.
        keepdims : bool, optional
            If True, the reduced axes are left in the result as dimensions with size
            one. Default is False.
        split_every : int
            Only used for lazy arrays. See `dask.array.reductions`.

        Returns
        -------
        reduced_array : ArrayObject or subclass of ArrayObject
            The reduced array object.
        """
        return self._reduction(
            "min", axes=axis, keepdims=keepdims, split_every=split_every
        )

    def max(
        self,
        axis: Optional[int | tuple[int, ...]] = None,
        keepdims: bool = False,
        split_every: int = 2,
    ) -> ArrayObject:
        """Maximum of array object over one or more axes. Only ensemble axes can be
        reduced.

        Parameters
        ----------
        axis : int or tuple of ints, optional
            Axis or axes along which a maxima are calculated. The default is to compute
            the mean of the flattened array. If this is a tuple of ints, the maxima are
            calculated over multiple axes. The indicated axes must be ensemble axes.
        keepdims : bool, optional
            If True, the reduced axes are left in the result as dimensions with size
            one. Default is False.
        split_every : int
            Only used for lazy arrays. See `dask.array.reductions`.

        Returns
        -------
        reduced_array : ArrayObject or subclass of ArrayObject
            The reduced array object.
        """
        return self._reduction(
            "max", axes=axis, keepdims=keepdims, split_every=split_every
        )

    def _weighted_axes(self, axes: tuple[int, ...]) -> dict[int, np.ndarray]:
        """Normalized probability weights of the given (non-negative) axes, for the
        axes that carry non-uniform weights."""
        weights = {}
        for axis in axes:
            axis_weights = _normalized_axis_weights(
                self.axes_metadata[axis], self.shape[axis]
            )
            if axis_weights is not None:
                weights[axis] = axis_weights
        return weights

    def _warn_if_weighted_axes(
        self, axes: Optional[int | tuple[int, ...]], reduction_func: str
    ) -> None:
        if axes is None:
            # A reduction over all axes includes every ensemble axis.
            axes = tuple(range(len(self.ensemble_shape)))
        else:
            axes = tuple(
                axis if axis >= 0 else len(self.shape) + axis
                for axis in number_to_tuple(axes)
            )
            if any(axis >= len(self.ensemble_shape) for axis in axes):
                return  # _reduction raises for base axes

        if self._weighted_axes(axes):
            warnings.warn(
                f"`{reduction_func}` over an ensemble axis carrying distribution "
                "(probability) weights ignores the weights. The ensemble members "
                "are unweighted and the distribution weights are applied when the "
                "ensemble is reduced: use `reduce_ensemble(axis=...)` for the "
                "probability-weighted mean.",
                UserWarning,
                stacklevel=3,
            )

    def _weighted_ensemble_mean(
        self, axes: int | tuple[int, ...], split_every: int = 2
    ) -> Self:
        """Probability-weighted mean over ensemble axes.

        Computes ``Σ_i p_i A_i / Σ_i p_i`` over each axis, where ``p_i`` are the
        weights carried by the axis metadata (see :class:`OrdinalAxis`); axes
        without (or with equal) weights are averaged with a plain mean. Over
        several axes the weights are the outer product of the per-axis weights.
        Works for NumPy, CuPy and lazy Dask arrays (the result stays lazy) and
        preserves the array dtype.
        """
        axes = tuple(
            axis if axis >= 0 else len(self.shape) + axis
            for axis in number_to_tuple(axes)
        )

        if self._is_base_axis(axes):
            raise RuntimeError("base axes cannot be reduced")

        weights = self._weighted_axes(axes)

        if not weights:
            # Equal weights (e.g. frozen phonons): the plain mean is exact, and
            # keeping it leaves such results bitwise unchanged.
            return self._reduction("mean", axes=axes, split_every=split_every)

        # Integer arrays (e.g. counts) take the configured float precision rather
        # than truncating the weights.
        array_object = self
        if self.array.dtype.kind not in "fc":
            array_object = self.__class__(
                **{
                    **self._copy_kwargs(exclude=("array",)),
                    "array": self.array.astype(get_dtype(complex=False)),
                }
            )

        # Average the equal-weight axes first: it shrinks the array before the
        # weighted pass, and the outer-product weights factorize over the axes.
        unweighted = tuple(axis for axis in axes if axis not in weights)
        if unweighted:
            array_object = array_object._reduction(
                "mean", axes=unweighted, split_every=split_every
            )
            weights = {
                axis - sum(other < axis for other in unweighted): axis_weights
                for axis, axis_weights in weights.items()
            }

        # A single multiply by the outer product of the per-axis weights, a small
        # host array spanning only the weighted axes. The real dtype matches the
        # array's precision (complex64 -> float32, ...), so the weights never
        # promote the result.
        ndim = len(array_object.shape)
        combined = np.ones((1,) * ndim)
        for axis, axis_weights in weights.items():
            shape = [1] * ndim
            shape[axis] = len(axis_weights)
            combined = combined * axis_weights.reshape(shape)

        xp = get_array_module(array_object.array)
        real_dtype = np.finfo(array_object.array.dtype).dtype
        array = array_object.array * xp.asarray(combined, dtype=real_dtype)

        weighted = array_object.__class__(
            **{**array_object._copy_kwargs(exclude=("array",)), "array": array}
        )
        return weighted._reduction(
            "sum", axes=tuple(weights), split_every=split_every
        )

    def _reduction(
        self,
        reduction_func: str,
        axes: Optional[int | tuple[int, ...]] = None,
        keepdims: bool = False,
        split_every: int = 2,
        **kwargs,
    ) -> Self:
        xp = get_array_module(self.array)

        if axes is None:
            if self.is_lazy:
                return getattr(da, reduction_func)(self.array)
            else:
                return getattr(xp, reduction_func)(self.array)

        axes = number_to_tuple(axes)

        axes = tuple(axis if axis >= 0 else len(self.shape) + axis for axis in axes)

        if self._is_base_axis(axes):
            raise RuntimeError("base axes cannot be reduced")

        ensemble_axes_metadata = copy.deepcopy(self.ensemble_axes_metadata)
        if not keepdims:
            ensemble_axes = tuple(range(len(self.ensemble_shape)))
            ensemble_axes_metadata = [
                axis_metadata
                for axis_metadata, axis in zip(ensemble_axes_metadata, ensemble_axes)
                if axis not in axes
            ]

        default_kwargs = self._copy_kwargs(exclude=("array",))

        kwargs = {**default_kwargs, **kwargs}

        if self.is_lazy:
            if reduction_func in ("std", "var") and self.device == "mps":
                # dask's moment_combine step casts to float64, which the
                # single-precision torch backend refuses. Reducing each axis in
                # one aggregate step skips it; the per-block partials it gathers
                # have the reduced shape.
                split_every = {
                    axis: max(self.array.numblocks[axis], 2) for axis in axes
                }
            kwargs["array"] = getattr(da, reduction_func)(
                self.array, axes, split_every=split_every, keepdims=keepdims
            )
        else:
            kwargs["array"] = getattr(xp, reduction_func)(
                self.array, axes, keepdims=keepdims
            )

        kwargs["ensemble_axes_metadata"] = ensemble_axes_metadata
        return self.__class__(**kwargs)

    def _arithmetic(
        self, other: Self | np.ndarray | da.core.Array | Number, func: str
    ) -> Self:
        other_array: np.ndarray | da.core.Array | Number
        if isinstance(other, self.__class__):
            self._check_is_compatible(other)
            other_array = other.array
        elif (
            isinstance(other, (np.ndarray, da.core.Array, Number))
            or (cp is not None and isinstance(other, cp.ndarray))
            or (
                backend.TorchNDArray is not None
                and isinstance(other, backend.TorchNDArray)
            )
        ):
            other_array = other
        elif func.startswith("__r"):
            # The left operand's own method has already declined, so Python
            # raises its usual TypeError naming both types.
            return NotImplemented
        else:
            raise NotImplementedError(
                f"arithmetic operation not implemented for {type(other).__name__}"
            )

        self_array = self.array
        if backend.tp is not None and get_array_module(self_array) is backend.tp:
            # dask infers a lazy result's dtype with NumPy's rules, under which a
            # NumPy scalar or array is strongly typed (float32 times np.float64(2)
            # is float64), and Metal holds no double precision. A Python scalar
            # is weakly typed to NumPy and torch alike, and a device array is
            # single precision.
            if isinstance(other_array, (np.generic, np.ndarray)):
                if other_array.ndim == 0:
                    other_array = other_array.item()
                else:
                    other_array = backend.tp.asarray(other_array)
        elif (
            cp is not None
            and isinstance(other_array, (np.ndarray, cp.ndarray, da.core.Array))
            and {get_array_module(self_array), get_array_module(other_array)}
            == {np, cp}
        ):
            # CuPy refuses a host array as an operand, a 0-d one included,
            # though it takes a NumPy scalar. The side on the host, measurement
            # or operand, is moved to the device, so both operand orders give
            # the same result there. On the device an array keeps its dtype, so
            # the result is promoted as NumPy promotes it on the CPU. A lazy
            # host operand is copied to the device block by block when the
            # result is computed.
            if get_array_module(self_array) is cp:
                other_array = copy_to_device(other_array, "gpu")
            else:
                self_array = copy_to_device(self_array, "gpu")

        # Through the operator module rather than a direct call of the method
        # named by func, so that an operand that returns NotImplemented hands
        # over to the other operand's reflected method, and a pair neither side
        # supports raises TypeError.
        name = func.strip("_")
        if hasattr(operator, name):
            array = getattr(operator, name)(self_array, other_array)
        else:  # a reflected operation: "__rtruediv__" is other / self
            array = getattr(operator, name[1:])(other_array, self_array)

        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["array"] = array
        return self.__class__(**kwargs)

    def _in_place_arithmetic(
        self, other: Self | np.ndarray | da.core.Array | Number, func: str
    ) -> Self:
        if (
            self.is_lazy
            or (hasattr(other, "is_lazy") and other.is_lazy)
            or isinstance(other, da.core.Array)
        ):
            raise RuntimeError(
                "inplace arithmetic operation not implemented for lazy measurement or"
                " arrays"
            )
        return self._arithmetic(other, func)

    def __mul__(self, other: Self) -> Self:
        return self._arithmetic(other, "__mul__")

    def __imul__(self, other: Self) -> Self:
        return self._in_place_arithmetic(other, "__imul__")

    def __truediv__(self, other: Self) -> Self:
        return self._arithmetic(other, "__truediv__")

    def __itruediv__(self, other: Self) -> Self:
        return self._in_place_arithmetic(other, "__itruediv__")

    def __rtruediv__(self, other: Self) -> Self:
        return self._arithmetic(other, "__rtruediv__")

    def __sub__(self, other: Self) -> Self:
        return self._arithmetic(other, "__sub__")

    def __rsub__(self, other: Self) -> Self:
        return self._arithmetic(other, "__rsub__")

    def __isub__(self, other: Self) -> Self:
        return self._in_place_arithmetic(other, "__isub__")

    def __add__(self, other: Self) -> Self:
        return self._arithmetic(other, "__add__")

    def __iadd__(self, other: Self) -> Self:
        return self._in_place_arithmetic(other, "__iadd__")

    def __pow__(self, other: Self) -> Self:
        return self._arithmetic(other, "__pow__")

    def __radd__(self, other: Self) -> Self:
        return self._arithmetic(other, "__radd__")

    def __rmul__(self, other: Self) -> Self:
        return self._arithmetic(other, "__rmul__")

    def __rpow__(self, other: Self) -> Self:
        return self._arithmetic(other, "__rpow__")

    # NumPy scalars and arrays, dask arrays and CuPy arrays on the left of an
    # operator defer to the reflected methods above, instead of coercing this
    # object to an array through __len__ and __getitem__, because their priority
    # is lower. __array_ufunc__ = None would also defer them, but dask treats any
    # object with shape, dtype and __array_ufunc__ as array-like and then reads
    # its ndim, which an ArrayObject lacks. The same deferral applies to NumPy's
    # in-place operators: `ndarray += m` leaves the ndarray unchanged and binds
    # the name to the new object returned by `m.__radd__`.
    __array_priority__ = 1000

    def _get_ensemble_axes_metadata_items(self, items):
        expanded_axes_metadatas = [
            axis_metadata.copy() for axis_metadata in self.ensemble_axes_metadata
        ]
        expanded_shape = list(self.ensemble_shape)
        for i, item in enumerate(items):
            if item is None:
                expanded_axes_metadatas.insert(i, UnknownAxis())
                expanded_shape.insert(i, 1)

        metadata = {}
        axes_metadata = []
        last_indexed = 0
        for item, expanded_axes_metadata, n in zip(
            items, expanded_axes_metadatas, expanded_shape
        ):
            last_indexed += 1
            if isinstance(item, Number):
                metadata = {
                    **metadata,
                    **expanded_axes_metadata.item_metadata(item, self.metadata),
                }
            else:
                axes_metadata += [_index_ensemble_axis(expanded_axes_metadata, item, n)]

        axes_metadata += expanded_axes_metadatas[last_indexed:]
        return axes_metadata, metadata

    def get_items(
        self,
        items: ArrayItemType | tuple[ArrayItemType, ...],
        keepdims: bool = False,
    ) -> dict:
        """Index the array and the corresponding axes metadata. Only ensemble axes can
        be indexed.

        Parameters
        ----------
        items : int or tuple of int or slice
            The array is indexed according to this.
        keepdims : bool, optional
            If True, all ensemble axes are left in the result as dimensions with size
            one. Default is False.

        Returns
        -------
        kwargs : dict
            The keyword arguments of the constructor of the indexed array object.
        """
        items = _validate_array_items(
            items, shape=self.ensemble_shape, keepdims=keepdims
        )
        ensemble_axes_metadata, metadata = self._get_ensemble_axes_metadata_items(items)

        kwargs = self._copy_kwargs(
            exclude=("array", "ensemble_axes_metadata", "metadata")
        )
        kwargs["array"] = self._array[items]
        kwargs["ensemble_axes_metadata"] = ensemble_axes_metadata
        kwargs["metadata"] = {**self.metadata, **metadata}
        return kwargs

    def __getitem__(self: ArrayObjectType, items) -> ArrayObjectType:
        return self.__class__(**self.get_items(items))

    def expand_dims(
        self,
        axis: Optional[int | tuple[int, ...]] = None,
        axis_metadata: Optional[list[AxisMetadata]] = None,
    ) -> Self:
        """Expand the shape of the array object.

        Parameters
        ----------
        axis : int or tuple of ints
            Position in the expanded axes where the new axis (or axes) is placed.
        axis_metadata : AxisMetadata or List of AxisMetadata, optional
            The axis metadata describing the expanded axes. Default is UnknownAxis.

        Returns
        -------
        expanded : ArrayObject or subclass of ArrayObject
            View of array object with the number of dimensions increased.
        """
        if axis is None:
            axis = (0,)

        axis = number_to_tuple(axis)

        if axis_metadata is None:
            axis_metadata = [UnknownAxis()] * len(axis)

        axis = normalize_axes(axis, self.shape)

        if any(a >= (len(self.ensemble_shape) + len(axis)) for a in axis):
            raise RuntimeError()

        ensemble_axes_metadata = copy.deepcopy(self.ensemble_axes_metadata)

        for a, am in zip(axis, axis_metadata):
            ensemble_axes_metadata.insert(a, am)

        kwargs = self._copy_kwargs(exclude=("array", "ensemble_axes_metadata"))
        kwargs["array"] = _expand_dims(self.array, axis=axis)
        kwargs["ensemble_axes_metadata"] = ensemble_axes_metadata
        return self.__class__(**kwargs)

    def squeeze(self, axis: Optional[tuple[int, ...]] = None) -> Self:
        """Remove axes of length one from array object.

        Parameters
        ----------
        axis : int or tuple of ints, optional
            Selects a subset of the entries of length one in the shape.

        Returns
        -------
        squeezed : ArrayObject or subclass of ArrayObject
            The input array object, but with all or a subset of the dimensions of length
            1 removed.
        """
        if len(self.array.shape) < len(self.base_shape):
            return self

        if axis is None:
            axis = tuple(range(len(self.shape)))
        else:
            axis = normalize_axes(axis, self.shape)

        # Not `self.shape[: -len(self.base_shape)]`: Python has no negative
        # zero, so for a base-less object (base_shape == ()) that slice is
        # `[:0]`, always empty, rather than `[:len(self.shape)]`.
        n_ensemble_dims = len(self.shape) - len(self.base_shape)
        shape = self.shape[:n_ensemble_dims]

        squeezed = tuple(
            np.where([(n == 1) and (i in axis) for i, n in enumerate(shape)])[0]
        )

        xp = get_array_module(self.array)

        kwargs = self._copy_kwargs(exclude=("array", "ensemble_axes_metadata"))

        kwargs["array"] = xp.squeeze(self.array, axis=squeezed)

        kwargs["ensemble_axes_metadata"] = [
            element
            for i, element in enumerate(self.ensemble_axes_metadata)
            if i not in squeezed
        ]

        result = self.__class__(**kwargs)
        if hasattr(self, "_device"):
            result._device = self._device
        return result

    def ensure_lazy(self, chunks: Chunks = "auto") -> Self:
        """Creates an equivalent lazy version of the array object.

        Parameters
        ----------
        chunks : int or tuple or str
            How to chunk the array. See `dask.array.from_array`.

        Returns
        -------
        lazy_array_object : ArrayObject or subclass of ArrayObject
            Lazy version of the array object.
        """

        if self.is_lazy:
            return self

        if chunks == "auto":
            chunks = _auto_ensemble_chunks(
                len(self.ensemble_shape), len(self.base_shape)
            )

        array = da.from_array(self.array, chunks=chunks)

        # by keyword: not every subclass takes the array as its first argument
        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["array"] = array
        return self.__class__(**kwargs)

    def lazy(self, chunks: str = "auto") -> Self:
        return self.ensure_lazy(chunks)

    def ensure_computed(self, **kwargs) -> Self:
        """Creates an equivalent in-memory version of the array object, leaving
        this object unchanged.

        The counterpart of `ensure_lazy`: an object already in memory is returned
        as it is, and a lazy one is computed into a new object. `compute` works in
        place, so this is the way to get an in-memory array while the caller's
        object stays lazy.

        Parameters
        ----------
        kwargs :
            Keyword arguments passed to `compute`.

        Returns
        -------
        computed_array_object : ArrayObject or subclass of ArrayObject
            In-memory version of the array object.
        """
        if not self.is_lazy:
            return self

        # by keyword: not every subclass takes the array as its first argument
        new_kwargs = self._copy_kwargs(exclude=("array",))
        new_kwargs["array"] = self.array
        return self.__class__(**new_kwargs).compute(**kwargs)

    def compute(
        self,
        progress_bar: bool | None = None,
        profiler: bool = False,
        resource_profiler: bool = False,
        **kwargs,
    ) -> Self | tuple[Self, tuple]:
        """Turn a lazy abTEM object into its in-memory equivalent.

        Parameters
        ----------
        progress_bar : bool
            Display a progress bar in the terminal or notebook during computation. The
            progress bar is only displayed with a local scheduler.
        profiler : bool
            Return Profiler class used to profile Dask's execution at the task level.
            Only execution with a local scheduler is profiled.
        resource_profiler : bool
            Return ResourceProfiler class used to profile Dask’s execution at the
            resource level.
        kwargs :
            Additional keyword arguments passed to `dask.compute`.
        """
        if not self.is_lazy:
            return self

        output, profilers = _compute(
            [self],
            progress_bar=progress_bar,
            profiler=profiler,
            resource_profiler=resource_profiler,
            **kwargs,
        )

        output_value = output[0]

        if profilers:
            return output_value, profilers

        return output_value

    def copy_to_device(self, device: str) -> Self:
        """Copy array to specified device.

        Parameters
        ----------
        device : str

        Returns
        -------
        object_on_device : ArrayObject
        """
        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["array"] = copy_to_device(self.array, device)

        return self.__class__(**kwargs)

    def to_cpu(self) -> Self:
        """Move the array to the host memory from an arbitrary source array."""
        return self.copy_to_device("cpu")

    def to_gpu(self, device: str = "gpu") -> Self:
        """Move the array from the host memory to a gpu."""
        return self.copy_to_device(device)

    def to_zarr(
        self, url: str, compute: bool = True, overwrite: bool = False, **kwargs
    ):
        """Write data to a zarr file.

        Parameters
        ----------
        url : str
            Location of the data, typically a path to a local file. A URL can also
            include a protocol specifier like s3:// for remote data.
        compute : bool
            If true compute immediately; return dask.delayed.Delayed otherwise.
        overwrite : bool
            If True, an existing zarr store at `url` is replaced. If False (default), it
            raises a `FileExistsError`, as any other existing file, or directory that is
            not empty, always does.
        kwargs :
            Keyword arguments passed to `dask.array.to_zarr`.
        """

        return ComputableList([self]).to_zarr(
            url=url, compute=compute, overwrite=overwrite, **kwargs
        )

    @classmethod
    def _pack_kwargs(cls, kwargs):
        attrs = {}
        for key, value in kwargs.items():
            if key == "ensemble_axes_metadata":
                attrs[key] = [axis_to_dict(axis) for axis in value]
            else:
                attrs[key] = value
        return attrs

    @classmethod
    def _unpack_kwargs(cls, attrs):
        kwargs = dict()
        kwargs["ensemble_axes_metadata"] = []
        for key, value in attrs.items():
            if key == "ensemble_axes_metadata":
                kwargs["ensemble_axes_metadata"] = [axis_from_dict(d) for d in value]
            elif key == "type":
                pass
            else:
                kwargs[key] = value

        return kwargs

    def _metadata_to_dict(self):
        metadata = copy.copy(self.metadata)
        metadata["axes"] = {
            f"axis_{i}": axis_to_dict(axis) for i, axis in enumerate(self.axes_metadata)
        }
        metadata["data_origin"] = f"abTEM_v{__version__}"
        metadata["type"] = self.__class__.__name__
        return metadata

    def _metadata_to_json(self):
        metadata = copy.copy(self.metadata)
        metadata["axes"] = {
            f"axis_{i}": axis_to_dict(axis) for i, axis in enumerate(self.axes_metadata)
        }
        metadata["data_origin"] = f"abTEM_v{__version__}"
        metadata["type"] = self.__class__.__name__
        return json.dumps(_json_safe(metadata))

    def to_tiff(self, filename: str, **kwargs):
        """Write data to a tiff file.

        Parameters
        ----------
        filename : str
            The filename of the file to write.
        kwargs :
            Keyword arguments passed to `tifffile.imwrite`.
        """
        tifffile = _optional_module(
            "tifffile",
            "tifffile",
            "This functionality of abTEM requires tifffile, see https://github.com/cgohlke/tifffile.",
            error=RuntimeError,
        )

        array = self.array
        if self.is_lazy:
            warnings.warn("Lazy arrays are computed in memory before writing to tiff.")
            _push_config_to_active_client()
            array = self._lazy_array.compute()

        return tifffile.imwrite(
            filename, array, description=self._metadata_to_json(), **kwargs
        )

    @classmethod
    def from_zarr(cls, url: str, chunks: Chunks = "auto") -> Self:
        """Read wave functions from a Zarr file.

        url : str
            Location of the data, typically a path to a local file. A URL can also
            include a protocol specifier like s3:// for remote data.
        chunks : tuple of ints or tuples of ints
            Passed to dask.array.from_array(), allows setting the chunks on
            initialisation, if the chunking scheme in the on-disc dataset is not optimal
            for the calculations to follow.
        """
        return from_zarr(url, chunks=chunks)

    @property
    def _has_base_chunks(self) -> bool:
        if not isinstance(self.array, da.core.Array):
            return False

        # Not `chunks[-len(self.base_shape):]`: the same -0 problem, mirrored --
        # for a base-less object that slice is `[0:]`, everything, rather than
        # `[len(chunks):]`, nothing.
        n_ensemble_dims = len(self.array.chunks) - len(self.base_shape)
        base_chunks = self.array.chunks[n_ensemble_dims:]
        return any(len(c) > 1 for c in base_chunks)

    def no_base_chunks(self):
        """Rechunk to remove chunks across the base dimensions.

        An array whose base dimensions are in one chunk is returned as it is.
        Otherwise dask chooses the chunks of the ensemble dimensions again, so that
        a block holds the whole base array of as many members as fit dask's
        `array.chunk-size`.
        """
        if not self._has_base_chunks:
            return self
        return self.rechunk(
            _auto_ensemble_chunks(len(self.ensemble_shape), len(self.base_shape))
        )

    @staticmethod
    def _apply_transform(
        array: np.ndarray,
        *args: tuple[np.ndarray, ...],
        transform_partial: Callable,
        array_object_partial: Callable,
        base_ndims: int,
        out_ndim: int,
        num_array_axes: Optional[int] = None,
        num_transform_args: Optional[int] = None,
    ) -> np.ndarray:
        axes = unpack_blockwise_args(args)

        # How many of the positional args are the ARRAY's axes is decided when
        # the graph is built -- it is the dask array's ndim, and
        # multi_output_blockwise passes exactly that many axis args ahead of
        # the transform's own partitioned args. Recovering it here from
        # len(array.shape), a property of whichever chunk actually turned up,
        # silently mis-splits `axes` the moment the two disagree: the tail of
        # the array's own axes is then fed to the transform's reconstruction
        # chain, which unwraps one level per stage and eventually tries to
        # build an object out of an AxisMetadata, raising an error that points
        # nowhere near here. Split on the graph-time counts instead, and if a
        # chunk contradicts them, say which side broke.
        if num_array_axes is None:
            num_array_axes = len(array.shape)
        elif num_array_axes != len(array.shape) or (
            num_transform_args is not None
            and len(axes) != num_array_axes + num_transform_args
        ):
            raise RuntimeError(
                "blockwise argument layout does not match the graph: it was "
                f"built for an array of ndim {num_array_axes} followed by "
                f"{num_transform_args} transform arg(s), but this task got a "
                f"chunk of shape {getattr(array, 'shape', None)} "
                f"(ndim {len(array.shape)}, type {type(array).__name__}) and "
                f"{len(axes)} axis arg(s) of types "
                f"{tuple(type(a).__name__ for a in axes)} "
                f"(base_ndims={base_ndims})."
            )

        array_axes = axes[:num_array_axes]
        # Not `array_axes[:-base_ndims]`: -0 is 0, not "the end" -- see the
        # comment in ArrayObject.squeeze for a base-less array_object.
        n_ensemble_axes = len(array_axes) - base_ndims
        ensemble_axes = array_axes[:n_ensemble_axes]
        transform_axes = axes[num_array_axes:]

        array_object = array_object_partial((array, list(ensemble_axes))).item()
        transform = transform_partial(*transform_axes).item()

        out_arrays = _calculate_new_array_per_energy(transform, array_object)

        if not isinstance(out_arrays, tuple):
            out_arrays = (out_arrays,)

        # one dimension per blockwise axis, from the graph (a transform
        # argument can span several, e.g. configurations x exit planes)
        packing = np.zeros((1,) * out_ndim, dtype=object)
        itemset(packing, 0, out_arrays)
        return packing

    def apply_transform(
        self, transform: ArrayObjectTransform, max_batch: int | str = "auto"
    ) -> ArrayObject | list[ArrayObject]:
        """Transform the wave functions by a given transformation.

        Parameters
        ----------
        transform : ArrayObjectTransform
            The array object transformation to apply.
        max_batch : int, optional
            The number of wave functions in each chunk of the Dask array.
            If 'auto' (default), the batch size is automatically chosen based on the
            abtem user configuration settings "dask.chunk-size" and
            "dask.chunk-size-gpu".

        Returns
        -------
        transformed_array_object : ArrayObject
            The transformed array object.
        """

        if self._has_base_chunks and not transform._allow_base_chunks:
            # Each lazy block is transformed on its own, so it must hold the
            # whole base array (the grid of a wave function or an image).
            return self.no_base_chunks().apply_transform(transform, max_batch)

        # A transform whose output size depends on the ensemble (a pixelated
        # detector's crop of a multi-energy ensemble) is fixed against the whole
        # ensemble here, before an eager call or a lazy block sees one energy.
        transform = transform._match_ensemble(self)

        new_arrays: (
            da.core.Array
            | np.ndarray
            | tuple[da.core.Array, ...]
            | tuple[np.ndarray, ...]
        )
        if self.is_lazy:
            if isinstance(max_batch, numbers.Integral):
                max_batch = int(max_batch * np.prod(self.base_shape))
            elif max_batch == "auto" and self.device == "gpu":
                from abtem.core.chunks import estimate_scan_batch_size

                n_probes = estimate_scan_batch_size(
                    self.base_shape, self.dtype, "gpu"
                )
                # Convert probes → total elements so validate_chunks
                # receives an int and skips its own config-based "auto" path.
                max_batch = int(n_probes * np.prod(self.base_shape))

            chunks = transform._default_ensemble_chunks + self._lazy_array.chunks

            shape = transform.ensemble_shape + self.shape

            validated_chunks = validate_chunks(
                shape=shape,
                chunks=chunks,
                max_elements=max_batch,
                dtype=self.dtype,
                device=self.device,
            )

            assert chunks[len(transform.ensemble_shape) :] == self._lazy_array.chunks

            old_axes = tuple(
                axis._to_blocks((c,))
                for axis, c in zip(self.axes_metadata, self._lazy_array.chunks)
            )

            new_axes = transform._partition_args(
                validated_chunks[: len(transform.ensemble_shape)]
            )

            # A block of multi_output_blockwise has one dimension per axis of
            # this array plus one per dimension of each partitioned transform
            # argument, not one per argument: MultisliceTransform passes a
            # frozen-phonon potential with several exit planes as one 2D
            # argument, and large constants as 0D arguments whose blocks can be
            # bare objects, so the count comes from the declared arguments. A
            # packed block with fewer dimensions breaks dask's concatenation
            # over dropped axes (AnnularDetector drops the wave-function axes).
            out_ndim = len(self.shape) + sum(len(axis.shape) for axis in new_axes)

            num_dropped_axes = tuple(
                len(shape) - len(out_shape) for out_shape in transform._out_shape(self)
            )

            # drop_axes = tuple(
            #     tuple(range(self.ensemble_dims, self.ensemble_dims + num_dropped_axis))
            #     for num_dropped_axis in num_dropped_axes
            # )

            n = len(transform.ensemble_shape)
            drop_axes = tuple(
                tuple(
                    range(
                        self.ensemble_dims + n,
                        self.ensemble_dims + num_dropped_axis + n,
                    )
                )
                for num_dropped_axis in num_dropped_axes
            )

            out_metas = transform._out_meta(self)

            array_object_partial = self._from_partitioned_args()
            transform_partial = transform._from_partitioned_args()

            declared_shapes = tuple(
                tuple(out_shape) for out_shape in transform._out_shape(self)
            )
            ensemble_sources = transform._out_ensemble_source(self)

            # multi_output_blockwise builds its dask graph directly from
            # array's own (natural, undeclared) ensemble axis order --
            # da.blockwise's out_ind there is never permuted relative to its
            # own array_symbols, so nothing in that graph physically moves a
            # block to a different axis position. Validate/build its chunks
            # in that same natural order (undo ensemble_sources' declared
            # reordering here) rather than the declared order, and apply the
            # declared reordering once, uniformly, below -- identically for
            # this lazy result and the eager one -- via an actual transpose.
            natural_shapes = tuple(
                _to_natural_order(shape, order)
                for shape, order in zip(declared_shapes, ensemble_sources)
            )

            new_arrays = multi_output_blockwise(
                self._apply_transform,
                array=self._lazy_array,
                chunks=validated_chunks,
                array_axes=old_axes,
                new_axes=new_axes,
                drop_axes=drop_axes,
                out_metas=out_metas,
                new_shapes=natural_shapes,
                array_object_partial=array_object_partial,
                transform_partial=transform_partial,
                base_ndims=len(self.base_shape),
                out_ndim=out_ndim,
            )
        else:
            new_arrays = _calculate_new_array_per_energy(transform, self)
            if not isinstance(new_arrays, tuple):
                new_arrays = (new_arrays,)
            ensemble_sources = transform._out_ensemble_source(self)

        new_arrays = tuple(
            _transpose_to_ensemble_source(array, order)
            for array, order in zip(new_arrays, ensemble_sources)
        )

        base_axes_metadatas = transform._out_base_axes_metadata(self)
        ensemble_axes_metadatas = transform._out_ensemble_axes_metadata(self)
        metadatas = transform._out_metadata(self)
        clss = transform._out_type(self)
        outputs = []
        for array, cls, base_axes_metadata, ensemble_axes_metadata, metadata in zip(
            new_arrays,
            clss,
            base_axes_metadatas,
            ensemble_axes_metadatas,
            metadatas,
        ):
            axes_metadata = ensemble_axes_metadata + base_axes_metadata
            output = cls.from_array_and_metadata(
                array, axes_metadata=axes_metadata, metadata=metadata
            )
            # When the source was on an accelerator but the output is
            # CPU-resident, record the computation device on the output so
            # _compute() selects the synchronous scheduler for the device work
            # still in its graph -- CuPy and Metal both need it.  Check
            # self.device (which honours _device on lazy arrays) rather
            # than inspecting the dask-array module, which always returns
            # numpy for a not-yet-computed lazy array.
            if self.device in ("gpu", "mps"):
                output._device = self.device
            outputs.append(output)

        if len(outputs) > 1:
            if self.is_lazy:
                return ComputableList(outputs)
            else:
                return outputs
        else:
            return outputs[0]

    def set_ensemble_axes_metadata(
        self, axes_metadata: AxisMetadata, axis: int
    ) -> Self:
        """Sets the axes metadata of an ensemble axis. The axes metadata are left
        unchanged when the new axis is refused.

        Parameters
        ----------
        axes_metadata : AxisMetadata
            The new axis metadata.
        axis : int
            The axis to set.

        Raises
        ------
        RuntimeError
            If the axis metadata does not fit the dimension, for example an ordinal
            axis with a different number of values.
        ValueError
            If an `EnergyAxis` contradicts the energy of the object.
        """

        old_axes_metadata = self._ensemble_axes_metadata
        self._ensemble_axes_metadata = list(old_axes_metadata)
        self._ensemble_axes_metadata[axis] = axes_metadata

        try:
            self._check_axes_metadata()
            self._check_energy_matches_energy_axes()
        except (RuntimeError, ValueError):
            self._ensemble_axes_metadata = old_axes_metadata
            raise

        return self

    def to_hyperspy(self, transpose: bool = True):
        """Convert ArrayObject to a Hyperspy signal.

        Parameters
        ----------
        transpose : bool, optional
            If True, transpose the base axes of the array before converting to a
            Hyperspy signal. Default is True.

        Returns
        -------
        signal : Hyperspy signal
            The converted Hyperspy signal.

        Raises
        ------
        ImportError
            If Hyperspy is not installed.

        RuntimeError
            If the number of base dimensions is not 1 or 2.

        Notes
        -----
        This method requires Hyperspy to be installed. You can find more information
        about Hyperspy at https://hyperspy.org.
        """
        hs = _optional_module(
            "hs",
            "hyperspy.api",
            "This functionality of *ab*TEM requires Hyperspy, see https://hyperspy.org.",
        )

        if self._base_dims == 1:
            signal_type = hs.signals.Signal1D
        elif self._base_dims == 2:
            signal_type = hs.signals.Signal2D
        else:
            raise RuntimeError()

        axes_base = _to_hyperspy_axes_metadata(
            self.base_axes_metadata,
            self.base_shape,
        )
        ensemble_axes_metadata = _to_hyperspy_axes_metadata(
            self.ensemble_axes_metadata,
            self.ensemble_shape,
        )

        # Not self.device: a detector's to_cpu=True (the default) moves a
        # measurement's array to numpy without updating the object's own
        # device label, so self.device can say "gpu" while self.array is
        # already a plain ndarray. get_array_module(self.array) reads the
        # real backing type instead of that possibly-stale label -- the same
        # fix as _stack below, and the pattern every other get_array_module
        # call in this file already uses.
        xp = get_array_module(self.array)

        axes_base_indices = tuple_range(
            offset=len(self.ensemble_shape), length=len(self.base_shape)
        )

        ensemble_axes = tuple_range(
            offset=0,
            length=len(self.ensemble_shape),
        )

        source = ensemble_axes + axes_base_indices
        destination = ensemble_axes + axes_base_indices[::-1]

        if transpose:
            # HyperSpy takes the axes in the order of the array's dimensions.
            axes_base = axes_base[::-1]
            if self.is_lazy:
                array = da.moveaxis(self.array, source=source, destination=destination)
            else:
                array = xp.moveaxis(self.array, source=source, destination=destination)
        else:
            array = self.array

        if backend.tp is not None and xp is backend.tp:
            # HyperSpy holds NumPy, dask or CuPy data, not torch backend arrays.
            array = asnumpy(array)

        s = signal_type(array, axes=ensemble_axes_metadata + axes_base)

        if self.is_lazy:
            s = s.as_lazy()

        return s

    def to_data_array(self):
        """Convert ArrayObject to a xarray DataArray. Requires xarray to be installed.

        Returns
        -------
        xarray.DataArray
            The converted xarray DataArray.

        Raises
        ------
        ImportError
            If xarray is not installed.
        """
        # Imported here: xarray (with pandas) adds ~0.4 s to `import abtem`.
        try:
            import xarray as xr  # type: ignore
        except ImportError as error:
            raise ImportError(
                "This functionality of *ab*TEM requires xarray, see https://xarray.dev/."
            ) from error

        coords = {}
        dims = []
        for n, axis in zip(self.shape, self.axes_metadata):
            x = np.array(axis.coordinates(n))
            if isinstance(x, np.ndarray) and len(x.shape) == 2:
                x = [f"{i}" for i in x]
            elif len(x.shape) == 1:
                pass
            else:
                raise ValueError("The shape of the coordinates is not supported.")

            dims.append(axis.label)

            dr = xr.DataArray(
                x, name=axis.label, dims=(axis.label,), attrs={"units": axis.units}
            )

            coords[axis.label] = dr

        attrs = copy.deepcopy(self.metadata)
        if "label" in attrs:
            attrs["long_name"] = attrs["label"]

        return xr.DataArray(self.array, dims=dims, coords=coords, attrs=attrs)

    def to_quantem(self):
        """
        Convert ArrayObject to quantem Dataset object. For an axis with an offset, the
        origin is the coordinate of its first sample, in the units of the sampling; other
        axes get origin 0 and sampling 1.

        The units of the axes are converted to quantem's spelling (for example "A" and
        "A^-1"), and an axis without units gets "pixels". The signal units are the
        "units" entry of the metadata, passed on unchanged; if there is none they are
        "arb. unit". The metadata is deep-copied into the metadata of the Dataset, so
        changing one does not change the other.

        A quantem Dataset holds NumPy arrays only: a lazy object is computed (the
        object itself stays lazy) and an array on a GPU is copied to the host.

        Returns
        -------
        dataset : quantem.core.datastructures.Dataset
        """

        em = _optional_module(
            "em",
            "quantem",
            "This functionality of *ab*TEM requires quantem, see https://github.com/electronmicroscopy/quantem.",
        )

        def _normalize_unit(unit):
            if unit is None:
                return "pixels"

            UNIT_MAP = {
                "Å": "A",
                "Ångström": "A",
                "Angstrom": "A",
                "1/Å": "A^-1",
                "Å^-1": "A^-1",
                "1/A": "A^-1",
            }

            return UNIT_MAP.get(unit, unit)

        sampling = []
        origin = []
        units = []

        for axis in self.axes_metadata:
            sampling.append(getattr(axis, "sampling", 1.0))
            units.append(_normalize_unit(getattr(axis, "units", None)))
            origin.append(getattr(axis, "offset", 0.0))

        # The signal units are the metadata units, as abTEM's own measurements set them
        # ("arb. unit" by default). quantem only displays them, and reads the same
        # symbols as abTEM ("Å", "%", "electrons"), so they are not normalized like
        # the axis units. An empty string is a dimensionless signal and stays empty.
        signal_units = self.metadata.get("units")
        if signal_units is None:
            signal_units = "arb. unit"

        # compute() replaces the array of the object it is called on; computing a
        # shallow copy leaves the caller lazy.
        exported = copy.copy(self).compute() if self.is_lazy else self

        # A quantem Dataset holds NumPy arrays only: it rejects CuPy arrays.
        dataset = em.core.datastructures.Dataset.from_array(
            array=asnumpy(exported.array),
            name=type(self).__name__,
            origin=tuple(origin),
            sampling=tuple(sampling),
            units=tuple(units),
            signal_units=signal_units,
        )

        # Dataset.from_array takes no metadata; Dataset.metadata is the dict it
        # holds, empty for a new dataset. Deep-copied, as in to_data_array, so that
        # nested values are not shared with this object.
        dataset.metadata.update(copy.deepcopy(self.metadata))

        return dataset

    @classmethod
    def _stack(
        cls,
        array_objects: tuple[ArrayObject, ...],
        axis_metadata: AxisMetadata,
        axis: int,
    ) -> Self:
        # Not array_objects[0].device: a detector's to_cpu=True (the
        # default) moves a measurement's array to numpy without updating
        # the object's own device label, so .device can say "gpu" while
        # .array is already a plain ndarray. Only used below in the eager
        # (xp.stack) branch -- the lazy (da.stack) branch below doesn't
        # need to know the concrete backing type -- but get_array_module
        # already handles a dask array via its _meta, so resolving it from
        # the real array here rather than the label is safe either way.
        xp = get_array_module(array_objects[0].array)

        if any(array.is_lazy for array in array_objects):
            array = da.stack(
                [array_object.array for array_object in array_objects], axis=axis
            )
        else:
            array = xp.stack(
                [array_object.array for array_object in array_objects], axis=axis
            )

        kwargs = array_objects[0]._copy_kwargs(exclude=("array",))

        kwargs["array"] = array
        ensemble_axes_metadata = [
            axis_metadata.copy() for axis_metadata in kwargs["ensemble_axes_metadata"]
        ]
        ensemble_axes_metadata.insert(axis, axis_metadata)
        kwargs["ensemble_axes_metadata"] = ensemble_axes_metadata
        if (
            isinstance(axis_metadata, EnergyAxis) and len(axis_metadata.values) > 1
        ) or _metadata_differs(array_objects, "energy"):
            # The first member's scalar energy is not that of the others. An EnergyAxis
            # carries every member's energy, as for a probe built with several energies.
            if "energy" in kwargs:
                kwargs["energy"] = None
            if "energy" in (kwargs.get("metadata") or {}):
                kwargs["metadata"]["energy"] = None
        if _tilts_differ(array_objects):
            tilt = np.array([_base_tilt(array) for array in array_objects])
            # A tilt axis is relative to the base tilt, which all members share.
            base_tilt = tilt - np.array(getattr(axis_metadata, "tilt", (0.0, 0.0)))
            if not np.allclose(base_tilt, base_tilt[0]):
                raise ValueError(_DIFFERENT_TILTS)
            kwargs["metadata"]["base_tilt_x"] = float(base_tilt[0, 0])
            kwargs["metadata"]["base_tilt_y"] = float(base_tilt[0, 1])
        return cls(**kwargs)

    def _partition_ensemble_axes_metadata(
        self, chunks: Optional[Chunks] = None, lazy: bool = True
    ):
        if len(self.ensemble_shape) == 0:
            ensemble_axes_metadata = _wrap_with_array([], 0)
        else:
            chunks = self._validate_ensemble_chunks(chunks)
            chunk_shape = tuple(len(c) for c in chunks)

            ensemble_axes_metadata = np.zeros(chunk_shape, dtype=object)
            for index, slic in iterate_chunk_ranges(chunks):
                itemset(
                    ensemble_axes_metadata,
                    index,
                    _chunk_axes_metadata(self.ensemble_axes_metadata, slic),
                )

        if lazy:
            ensemble_axes_metadata = da.from_array(ensemble_axes_metadata, chunks=1)

        return ensemble_axes_metadata

    @property
    def _default_ensemble_chunks(self):
        if self.is_lazy:
            return self._lazy_array.chunks[: self.ensemble_dims]
        else:
            return -1

    def _partition_args(self, chunks: Optional[Chunks] = None, lazy: bool = True):
        if chunks is None and self.is_lazy:
            # See the comment in ArrayObject.squeeze: -0 is 0, not "the end".
            n_ensemble_dims = len(self._lazy_array.chunks) - len(self.base_shape)
            chunks = self._lazy_array.chunks[:n_ensemble_dims]
        elif chunks is None:
            chunks = (1,) * len(self.ensemble_shape)

        ensemble_chunks = self._validate_ensemble_chunks(chunks)
        if lazy:
            xp = get_array_module(self.array)
            array = self.ensure_lazy()._lazy_array

            if ensemble_chunks != array.chunks:
                array = array.rechunk(
                    ensemble_chunks + array.chunks[len(ensemble_chunks) :]
                )

            ensemble_axes_metadata = self._partition_ensemble_axes_metadata(
                chunks=ensemble_chunks
            )

            ndims = len(self.ensemble_shape)

            def _combine_args(*args):
                combined = args[0], args[1].item()
                return _wrap_with_array(combined, ndims)

            blocks = da.blockwise(
                _combine_args,
                tuple_range(ndims),
                array,
                tuple_range(len(array.shape)),
                ensemble_axes_metadata,
                tuple_range(ndims),
                align_arrays=False,
                concatenate=True,
                dtype=object,
                meta=np.array((), dtype=object),
            )
        else:
            # Partitioning (e.g. of a lazy potential for an eager multislice)
            # leaves the caller's object lazy
            array = self.ensure_computed().array
            if len(self.ensemble_shape) == 0:
                blocks = np.zeros((), dtype=object)
            else:
                chunk_shape = tuple(len(c) for c in chunks)
                blocks = np.zeros(chunk_shape, dtype=object)

            ensemble_axes_metadata = self._partition_ensemble_axes_metadata(
                chunks, lazy=False
            )

            for block_indices, chunk_range in iterate_chunk_ranges(chunks):
                itemset(
                    blocks,
                    block_indices,
                    (array[chunk_range], ensemble_axes_metadata[block_indices]),
                )

        return (blocks,)

    @classmethod
    def _from_partitioned_args_func(cls, *args, **kwargs):
        args = unpack_blockwise_args(args)

        array, ensemble_axes_metadata = args[0]
        assert isinstance(ensemble_axes_metadata, list)

        new_array_object = cls(
            array=array, ensemble_axes_metadata=ensemble_axes_metadata, **kwargs
        )
        ndims = new_array_object.ensemble_dims
        return _wrap_with_array(new_array_object, ndims)

    def _from_partitioned_args(self):
        return partial(
            self._from_partitioned_args_func,
            **self._copy_kwargs(exclude=("array", "ensemble_axes_metadata")),
        )


def _expand_dims(
    array: np.ndarray | da.core.Array, axis: int | tuple | list
) -> np.ndarray:
    if isinstance(axis, int):
        axis = (axis,)

    out_ndim = len(axis) + array.ndim
    axis = validate_axis(axis, out_ndim)

    assert not isinstance(axis, int)

    shape_it = iter(array.shape)
    shape = [1 if ax in axis else next(shape_it) for ax in range(out_ndim)]

    return array.reshape(shape)


def from_zarr(url: str, chunks: Optional[Chunks] = None):
    """Read abTEM data from zarr (supports legacy and canonical formats).

    Parameters
    ----------
    url : str or path
        Location of the data. A URL can include a protocol specifier like s3:// for
        remote data. For Zarr 3 zip stores, this should be a path to a .zip file.
    chunks :  tuple of ints or tuples of ints
        Passed to dask.array.from_array(), allows setting the chunks on initialisation,
        if the chunking scheme in the on-disc dataset is not optimal for the
        calculations to follow.

    Returns
    -------
    imported : ArrayObject
    """
    import zarr

    # --- Helper: decode tuples ---
    def decode_types(obj):
        if isinstance(obj, dict):
            if obj.get("_type") == "tuple":
                return tuple(decode_types(v) for v in obj["_value"])
            return {k: decode_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [decode_types(v) for v in obj]
        else:
            return obj

    # --- Open store ---
    url = os.fspath(url)
    is_zip = url.endswith(".zip")

    if is_zip:
        store = zarr.storage.ZipStore(url, mode="r")
        root = zarr.open(store=store, mode="r")
    else:
        root = zarr.open(url, mode="r")

    # --- Detect format ---
    if "metadata0" in root.attrs:
        return _from_zarr_canonical(root, chunks, decode_types, url)
    elif "kwargs0" in root.attrs:
        return _from_zarr_legacy(root, chunks, decode_types, url)
    else:
        raise ValueError("Zarr file does not contain recognizable abTEM metadata.")


def _from_zarr_canonical(root, chunks, decode_types, url):
    import dask.array as da

    import abtem

    imported = []
    i = 0

    while True:
        key = f"metadata{i}"
        if key not in root.attrs:
            break

        metadata = decode_types(root.attrs[key]).copy()

        metadata.pop("data_origin", None)
        cls_name = metadata.pop("type")
        cls = getattr(abtem, cls_name)

        kwargs = metadata.pop("kwargs", None)
        axes_dict = metadata.pop("axes")

        # Preserve axis order
        axes_list = [
            axis_from_dict(axes_dict[k])
            for k in sorted(axes_dict, key=lambda x: int(x.split("_")[1]))
        ]

        zarr_array = root[f"array{i}"]

        if chunks == "auto":
            # Respect cls._base_dims the same way the legacy loader below
            # already does: dask's own "auto" heuristic doesn't know which
            # trailing axes are an ArrayObject's base (measurement) axes, and
            # several of abTEM's own lazy operations (e.g. interpolate_line)
            # assume those are never split across chunks. chunks=None (the
            # default) already avoids this by mirroring whatever to_zarr
            # actually wrote, which itself never splits base axes -- this
            # branch only matters if a caller explicitly opts into "auto".
            num_ensemble_axes = zarr_array.ndim - cls._base_dims
            array_chunks = _auto_ensemble_chunks(num_ensemble_axes, cls._base_dims)
        elif chunks is None:
            array_chunks = zarr_array.chunks
        else:
            array_chunks = chunks

        array = da.from_array(zarr_array, chunks=array_chunks)

        _drop_stale_scalar_energy(
            axes_list,
            [metadata, *([] if kwargs is None else [kwargs])],
            f"The zarr file {url}",
        )

        try:
            obj = cls.from_array_and_metadata(
                array,
                axes_metadata=axes_list,
                metadata=metadata,
            )
        except NotImplementedError:
            # The class rebuilds only from its constructor kwargs, which every
            # canonical file since abTEM 1.0.10 stores.
            if kwargs is None:
                raise

            kwargs = cls._unpack_kwargs(kwargs)
            kwargs["array"] = array
            kwargs["metadata"] = metadata

            obj = cls(**kwargs)

        imported.append(obj)

        i += 1

    return imported[0] if len(imported) == 1 else imported


def _from_zarr_legacy(root, chunks, decode_types, url):
    import dask.array as da
    from dask import config

    import abtem

    imported = []
    i = 0
    types = []

    # Collect legacy types
    while True:
        key = f"type{i}"
        if key not in root.attrs:
            break
        types.append(root.attrs[key])
        i += 1

    for i, cls_name in enumerate(types):
        # Legacy files (written by abTEM <= 1.0.9) may hold any ArrayObject
        # subclass, e.g. Waves or PotentialArray, not just measurements; all
        # of them are exported from the top-level abtem namespace.
        cls = getattr(abtem, cls_name)

        packed_kwargs = decode_types(root.attrs[f"kwargs{i}"])
        kwargs = cls._unpack_kwargs(packed_kwargs)

        num_ensemble_axes = len(kwargs["ensemble_axes_metadata"])

        zarr_array = root[f"array{i}"]

        if chunks == "auto":
            array_chunks = _auto_ensemble_chunks(num_ensemble_axes, cls._base_dims)
        elif chunks is None:
            array_chunks = zarr_array.chunks
        else:
            array_chunks = chunks

        array = da.from_array(zarr_array, chunks=array_chunks)

        _drop_stale_scalar_energy(
            kwargs["ensemble_axes_metadata"],
            [kwargs, kwargs.get("metadata") or {}],
            f"The zarr file {url}",
        )

        with config.set({"warnings.overspecified-grid": False}):
            imported.append(cls(array, **kwargs))

    return imported[0] if len(imported) == 1 else imported


def validate_axis_metadata(
    axis_metadata: Optional[AxisMetadata | Sequence[str] | dict],
) -> AxisMetadata:
    validated_axis_metadata: AxisMetadata
    if axis_metadata is None:
        validated_axis_metadata = UnknownAxis()

    elif isinstance(axis_metadata, (tuple, list)):
        if not all(isinstance(element, str) for element in axis_metadata):
            raise ValueError("All elements in the list must be strings.")

        validated_axis_metadata = OrdinalAxis(values=tuple(axis_metadata))

    elif isinstance(axis_metadata, dict):
        validated_axis_metadata = OrdinalAxis(**axis_metadata)

    elif not isinstance(axis_metadata, AxisMetadata):
        raise ValueError(
            "axis_metadata must be a dict, sequence of strings or an AxisMetadata"
            "object."
        )
    elif isinstance(axis_metadata, OrdinalAxis):
        validated_axis_metadata = axis_metadata
    else:
        raise ValueError(
            "axis_metadata must be a dict, sequence of strings or an AxisMetadata"
            f"object. Not {type(axis_metadata).__name__}."
        )

    return validated_axis_metadata


def _short(value: Any, width: int = 40) -> str:
    text = str(value)
    return text if len(text) <= width else text[: width - 3] + "..."


def _describe_field(key: str, a: Any, b: Any) -> str:
    """A field with its two differing values. Sequences are described by their length
    or by their first differing element, which a shortened printout would cut off."""
    sequences = (tuple, list, np.ndarray)
    if (
        isinstance(a, sequences)
        and isinstance(b, sequences)
        and np.ndim(a) > 0
        and np.ndim(b) > 0
    ):
        if len(a) != len(b):
            return f"{key} of length {len(a)} vs {len(b)}"

        for i, (x, y) in enumerate(zip(a, b)):
            try:
                differs = not np.allclose(x, y)
            except TypeError:  # elements that are not numbers
                differs = bool(x != y)
            if differs:
                x, y = (v.item() if isinstance(v, np.generic) else v for v in (x, y))
                return f"{key}[{i}] {_short(x)} vs {_short(y)}"

    return f"{key} {_short(a)} vs {_short(b)}"


def _differing_fields(a: AxisMetadata, b: AxisMetadata) -> str:
    """The fields in which two axes differ, each with both values. A field differs by
    the rule of the axes' equality."""
    if type(a) is not type(b):
        return f"type {type(a).__name__} vs {type(b).__name__}"

    return ", ".join(
        _describe_field(key, a.__dict__[key], b.__dict__[key])
        for key in a.__dict__
        if not safe_equality(a, b, exclude=tuple(k for k in a.__dict__ if k != key))
    )


def _check_same_axes(
    array_objects: Sequence[ArrayObject], joined: Optional[int] = None
) -> None:
    """Raise a ValueError when an array object has a number of axes, or axis metadata
    along an axis other than `joined`, different from the first one's. It names the
    first axis that differs and the fields in which it does."""
    first = array_objects[0].axes_metadata
    for i, other in enumerate(array_objects[1:], start=1):
        other_axes = other.axes_metadata
        if len(first) != len(other_axes):
            raise ValueError(
                f"array objects 0 and {i} have different numbers of axes: "
                f"{len(first)} and {len(other_axes)} axes"
            )
        for j, (a, b) in enumerate(zip(first, other_axes)):
            if j != joined and a != b:
                raise ValueError(
                    f"array objects 0 and {i} have different axes along axis {j} "
                    f"'{a.label}': {_differing_fields(a, b)}"
                )


_DIFFERENT_TILTS = (
    "The waves have different beam tilts, which would be lost. Stack them with an "
    "abtem.core.axes.TiltAxis holding their tilts, or build them with an array of tilts."
)


def _metadata_differs(arrays: Sequence[ArrayObject], key: str) -> bool:
    first = arrays[0].metadata.get(key)
    return any(array.metadata.get(key) != first for array in arrays[1:])


def _base_tilt(array: ArrayObject) -> tuple[float, float]:
    return tuple(array.metadata.get(f"base_tilt_{x}", 0.0) for x in "xy")


def _tilts_differ(arrays: Sequence[ArrayObject]) -> bool:
    """Whether ``arrays`` are waves, which are propagated, with different tilts."""
    return hasattr(arrays[0], "base_tilt") and any(
        _base_tilt(array) != _base_tilt(arrays[0]) for array in arrays[1:]
    )


def stack(
    arrays: Sequence[ArrayObjectType],
    axis_metadata: Optional[AxisMetadata | Sequence[str] | dict] = None,
    axis: int = 0,
) -> ArrayObjectType:
    """Stack multiple array objects (e.g. Waves and BaseMeasurements) along a new
    ensemble axis.

    Parameters
    ----------
    arrays : sequence of array objects
        Each abTEM array object must have the same type and shape.
    axis_metadata : AxisMetadata
        The axis metadata describing the new axis.
    axis : int
        The ensemble axis in the resulting array object along which the input arrays are
        stacked.

    Returns
    -------
    array_object : ArrayObject
        The stacked array object of the same type as the input.

    Raises
    ------
    ValueError
        If the axes of the array objects differ, since the stacked array object has
        one set of axes for all of them, or if waves have different beam tilts and
        `axis_metadata` is not a tilt axis that holds them.
    """

    # if not all(isinstance(array, ArrayObject) for array in arrays):
    #    raise ValueError("arrays must be a sequence of array objects.")

    assert axis <= len(arrays[0].ensemble_shape)
    assert axis >= 0

    axis_metadata = validate_axis_metadata(axis_metadata)
    _check_same_axes(arrays)

    return arrays[0]._stack(arrays, axis_metadata, axis)


def concatenate(arrays: Sequence[ArrayObject], axis: int = 0) -> ArrayObject:
    """Join a sequence of abTEM array classes along an existing axis.

    Parameters
    ----------
    arrays : sequence of array objects
        Each abTEM array object must have the same type and shape, except in the
        dimension corresponding to axis. The axis metadata along the concatenated
        axis must be compatible for concatenation, and that along every other axis
        must be equal.
    axis : int, optional
        The axis along which the arrays will be joined. Default is 0.

    Returns
    -------
    array_object : ArrayObject
        The concatenated array object of the same type as the input.

    Raises
    ------
    ValueError
        If the axes other than the concatenated one differ between the array objects, or
        the beam tilts of waves do.
    RuntimeError
        If the axis metadata along the concatenated axis cannot be concatenated.
    """

    _check_same_axes(arrays, joined=axis % len(arrays[0].axes_metadata))
    if _tilts_differ(arrays):
        raise ValueError(_DIFFERENT_TILTS)

    xp = get_array_module(arrays[0].array)

    if any(has_array.is_lazy for has_array in arrays):
        array = da.concatenate([has_array.array for has_array in arrays], axis=axis)
    else:
        array = xp.concatenate([has_array.array for has_array in arrays], axis=axis)

    cls = arrays[0].__class__

    concatenated_axes_metadata = arrays[0].axes_metadata[axis]
    for has_array in arrays[1:]:
        concatenated_axes_metadata = concatenated_axes_metadata.concatenate(
            has_array.axes_metadata[axis]
        )

    axes_metadata = copy.deepcopy(arrays[0].axes_metadata)
    axes_metadata[axis] = concatenated_axes_metadata

    metadata = arrays[0].metadata
    # The scalar energy of the first array is not that of the others once the
    # EnergyAxis holds theirs (see `stack`).
    if (
        _metadata_differs(arrays, "energy")
        or _contradicting_energy_axis(metadata.get("energy"), axes_metadata) is not None
    ):
        metadata = {**metadata, "energy": None}

    return cls.from_array_and_metadata(
        array=array, axes_metadata=axes_metadata, metadata=metadata
    )


def swapaxes(array_object, axis1, axis2):
    xp = get_array_module(array_object.array)

    if array_object.is_lazy:
        array = da.swapaxes(array_object.array, axis1, axis2)
    else:
        array = xp.swapaxes(array_object.array, axis1, axis2)

    cls = array_object.__class__

    axes_metadata = copy.copy(array_object.axes_metadata)
    axes_metadata[axis2], axes_metadata[axis1] = (
        axes_metadata[axis1],
        axes_metadata[axis2],
    )

    return cls.from_array_and_metadata(
        array=array, axes_metadata=axes_metadata, metadata=array_object.metadata
    )


def moveaxis(
    array_object: ArrayObject,
    source: tuple[int, ...],
    destination: tuple[int, ...],
) -> ArrayObject:
    xp = get_array_module(array_object.array)

    if array_object.is_lazy:
        array = da.moveaxis(array_object.array, source, destination)
    else:
        array = xp.moveaxis(array_object.array, source, destination)

    axes_metadata = copy.copy(array_object.axes_metadata)

    for s, d in zip(reversed(source), reversed(destination)):
        element = axes_metadata.pop(s)
        axes_metadata.insert(d, element)

    return array_object.__class__.from_array_and_metadata(
        array=array, axes_metadata=axes_metadata, metadata=array_object.metadata
    )
