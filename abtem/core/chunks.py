"""Module for determining chunk sizes of Dask arrays."""

from __future__ import annotations

import itertools
import warnings
from functools import reduce
from itertools import accumulate
from numbers import Integral
from operator import mul
from typing import Generator, Optional, TypeGuard, Union

import numpy as np
from dask.utils import parse_bytes

from abtem.core import config
from abtem.core.backend import _visible_gpu_count

Chunks = Union[int, str, tuple[Union[int, str, tuple[int, ...]], ...]]
ChunksTuple = tuple[Union[int, str, tuple[int, ...]], ...]
ValidatedChunks = tuple[tuple[int, ...], ...]


def is_tuple_of_ints(x: Chunks) -> TypeGuard[tuple[int, ...]]:
    return isinstance(x, tuple) and all(isinstance(c, int) for c in x)


def is_tuple_of_tuple_of_ints(x: Chunks) -> TypeGuard[tuple[tuple[int, ...], ...]]:
    return isinstance(x, tuple) and all(
        isinstance(x1, tuple) and all(isinstance(c, int) for c in x1) for x1 in x
    )


def is_tuple_of_ints_or_tuple_of_ints(
    x: Chunks,
) -> TypeGuard[tuple[tuple[int, ...], ...]]:
    return isinstance(x, tuple) and all(
        isinstance(x1, int)
        or (isinstance(x1, tuple) and all(isinstance(c, int) for c in x1))
        for x1 in x
    )


def is_tuple_of_ints_or_tuple_of_tuple_of_ints(
    x: Chunks,
) -> TypeGuard[tuple[int | tuple[int, ...], ...]]:
    return is_tuple_of_ints(x) or is_tuple_of_tuple_of_ints(x)


def is_validated_chunks(x: Chunks) -> TypeGuard[ValidatedChunks]:
    """
    Check if the input is are valid chunk sizes.

    Parameters
    ----------
    x : int or tuple of int or tuple of tuple of int or str
        The chunk sizes of the Dask array.

    Returns
    -------
    TypeGuard[ValidatedChunks]
        True if the input is a valid chunk size.
    """
    return is_tuple_of_tuple_of_ints(x)


def assert_chunks_match_shape(shape: tuple[int, ...], chunks: ValidatedChunks) -> None:
    if not all(sum(c) == s for s, c in zip(shape, chunks)):
        raise ValueError(f"chunks must match shape, got {chunks} for shape {shape}")


def chunk_ranges(chunks: ValidatedChunks) -> tuple[tuple[tuple[int, int], ...], ...]:
    """
    Get the start and end indices for each chunk.

    Parameters
    ----------
    chunks : tuple of tuple of int
        The chunk sizes of the Dask array.

    Returns
    -------
    tuple of tuple of tuple of two int
        The range of indices for each chunk.
    """
    return tuple(
        tuple((cumchunks - cc, cumchunks) for cc, cumchunks in zip(c, accumulate(c)))
        for c in chunks
    )


def iterate_chunk_ranges(chunks: ValidatedChunks):
    """
    Iterate over the chunk ranges.

    Parameters
    ----------
    chunks : tuple of tuple of int
        The chunk sizes of the Dask array.

    Yields
    ------
    block_indices : tuple of int
        The indices of the current block.
    slices : tuple of slice
        The slices indexing the current block.
    """
    chunk_shape = tuple(len(c) for c in chunks)
    for block_indices, chunk_range in zip(
        itertools.product(*(range(n) for n in chunk_shape)),
        itertools.product(*chunk_ranges(chunks)),
    ):
        slic = tuple(slice(*cr) for cr in chunk_range)

        yield block_indices, slic


def fill_in_chunk_sizes(
    shape: tuple[int, ...], chunks: tuple[int | tuple[int, ...], ...]
) -> ValidatedChunks:
    validated_chunks = []
    for s, c in zip(shape, chunks):
        if isinstance(c, tuple):
            validated_chunks.append(c)
        elif isinstance(c, int):
            if c == -1:
                validated_chunks.append((s,))
            else:
                chunk_size = (c,) * (s // c)
                if s % c:
                    chunk_size += (s % c,)
                validated_chunks.append(chunk_size)
        else:
            raise RuntimeError("Invalid chunk type")

    return tuple(validated_chunks)


def check_chunks_match_shape_length(shape: tuple[int, ...], chunks: Chunks) -> None:
    if isinstance(chunks, tuple) and not len(shape) == len(chunks):
        raise ValueError(f"length of shape: {shape} does not match chunks {chunks}")


def validate_chunks(
    shape: tuple[int, ...],
    chunks: Chunks,
    max_elements: int | str = "auto",
    dtype: Optional[np.dtype] = None,
    device: str = "cpu",
) -> ValidatedChunks:
    """
    Validate the chunks for a Dask array based on the shape and a maximum number of
    elements.

    Parameters
    ----------
    shape : tuple of int
        The shape of the array.
    chunks : int or tuple of int or str
        The chunk sizes of the Dask array. If an integer, the array will be split into
        equal chunks. If a tuple, the array will be split into the specified chunks.
        If "auto", the chunks will be determined automatically based on the shape and
        the maximum number of elements.
    max_elements : int or str
        The maximum number of elements in a chunk. If "auto", the maximum number of
        elements will be determined based on the maximum number of bytes per chunk and
        the dtype.
    dtype : numpy.dtype
        The dtype of the array.
    device : str
        The device the array will be stored on.

    Returns
    -------
    tuple of tuple of int
        The chunk sizes of the Dask array.
    """
    check_chunks_match_shape_length(shape, chunks)

    if is_validated_chunks(chunks):
        validated_chunks = chunks

    elif chunks == -1:
        validated_chunks = validate_chunks(shape, shape)

    elif isinstance(chunks, int):
        max_elements = chunks
        chunks = ("auto",) * len(shape)
        validated_chunks = _auto_chunks(
            shape, chunks, max_elements, dtype=dtype, device=device
        )

    elif isinstance(chunks, str):
        raise NotImplementedError()

    elif any(isinstance(c, str) for c in chunks):
        validated_chunks = _auto_chunks(
            shape, chunks, max_elements, dtype=dtype, device=device
        )

    elif is_tuple_of_ints_or_tuple_of_ints(chunks):
        validated_chunks = fill_in_chunk_sizes(shape, chunks)

    else:
        raise ValueError(
            "chunks must be an integer, a tuple of integers a tuple of tuple of"
            f"integers or 'auto' got {chunks}"
        )

    assert_chunks_match_shape(shape, validated_chunks)

    return validated_chunks


def _chunk_bytes(device: str) -> int:
    """The size in bytes that an automatically sized chunk on the device may reach."""
    if device == "gpu":
        return parse_bytes(config.get("dask.chunk-size-gpu"))
    elif device in ("cpu", "mps"):
        # Metal shares the machine's memory with the host instead of having
        # its own VRAM, so the host chunk size is what actually bounds a
        # chunk there -- 'chunk-size-gpu' is sized for a discrete card.
        return parse_bytes(config.get("dask.chunk-size"))
    else:
        raise RuntimeError(f"Unknown device: {device}")


def _auto_chunks(
    shape: tuple[int, ...],
    chunks: ChunksTuple,
    max_elements: str | int = "auto",
    dtype: Optional[np.dtype] = None,
    device: str = "cpu",
) -> ValidatedChunks:
    """
    Automatically determine the chunks for a Dask array based on the shape and a maximum
    number of elements.

    Parameters
    ----------
    shape : tuple of int
        The shape of the array.
    chunks : tuple of int or str
        The chunk sizes of the Dask array. If an integer, the array will be split into
        equal chunks. If a tuple, the array will be split into the specified chunks.
        If "auto", the chunks will be determined automatically based on the shape and
        the maximum number of elements.
    max_elements : int or str
        The maximum number of elements in a chunk. If "auto", the maximum number of
        elements will be determined based on the maximum number of bytes per chunk and
        the dtype.
    dtype : numpy.dtype
        The dtype of the array.
    device : str
        The device the array will be stored on.

    Returns
    -------
    tuple of tuple of int
        The chunk sizes of the Dask array.
    """
    check_chunks_match_shape_length(shape, chunks)

    if max_elements == "auto":
        chunk_bytes = _chunk_bytes(device)

        if dtype is None:
            raise ValueError("auto selecting chunk sizes requires dtype")

        max_elements = int(np.floor(chunk_bytes) / np.dtype(dtype).itemsize)

    elif isinstance(max_elements, str):
        max_elements = int(
            np.floor(parse_bytes(max_elements) / np.dtype(dtype).itemsize)
        )

    elif not isinstance(max_elements, int):
        raise ValueError("limit must be an integer or a string")

    normalized_chunks = tuple(s if c == -1 else c for s, c in zip(shape, chunks))

    # minimum_chunks = tuple(
    #     1 if c == "auto" else c for s, c in zip(shape, normalized_chunks)
    # )

    current_chunks = []
    max_chunks = []
    for n, c in zip(shape, normalized_chunks):
        if c == "auto":
            current_chunks.append(1)
            max_chunks.append(n)
        elif isinstance(c, int):
            current_chunks.append(c)
            max_chunks.append(c)
        elif isinstance(c, tuple):
            current_chunks.append(max(c))
            max_chunks.append(max(c))
        else:
            raise RuntimeError()

    autodims = [i for i, c in enumerate(normalized_chunks) if c == "auto"]

    j = 0
    while len(autodims):
        # autodims = [i for i in autodims if current_chunks[i] != maximum_chunks[i]]
        if len(autodims) == 0:
            break

        j = j % len(autodims)

        current_chunks[autodims[j]] = min(
            current_chunks[autodims[j]] + 1, shape[autodims[j]]
        )

        total = reduce(mul, current_chunks)

        if total > max_elements:
            current_chunks[autodims[j]] -= 1
            if current_chunks[autodims[j]] == 0:
                raise RuntimeError(
                    "Object cannot be automatically chunked; consider increasing chunk-size parameter!"
                )
            break

        if current_chunks == max_chunks:
            break

        j += 1

    chunks = ()
    for i, c in enumerate(normalized_chunks):
        if c == "auto":
            chunks += (current_chunks[i],)
        else:
            chunks += (c,)

    chunks = validate_chunks(shape, chunks, max_elements, dtype)
    return chunks


def equal_sized_chunks(
    num_items: int, num_chunks: Optional[int] = None, chunk_size: Optional[int] = None
) -> tuple[int, ...]:
    """
    Split an n integer into m (almost) equal integers, such that the sum of smaller
    integers equals n.

    Parameters
    ----------
    num_items: int
        The integer to split.
    num_chunks: int
        The number integers n will be split into.
    chunk_size: int
        The size of each chunk.

    Returns
    -------
    tuple of int
        The split integers.
    """
    if num_items == 0:
        return ()

    if num_chunks is not None and chunk_size is not None:
        raise RuntimeError("specify either num_chunks or chunks, not both")

    if num_chunks is None:
        if chunk_size is not None:
            num_chunks = (num_items + (-num_items % chunk_size)) // chunk_size
        else:
            raise RuntimeError("either num_chunks or chunks must be specified")

    if num_items < num_chunks:
        raise RuntimeError(
            f"num_chunks ({num_chunks}) may not be larger than num_items ({num_items})"
        )

    elif num_items % num_chunks == 0:
        chunks = tuple([num_items // num_chunks] * num_chunks)
    else:
        zp = num_chunks - (num_items % num_chunks)
        pp = num_items // num_chunks
        chunks = tuple(pp + 1 if i >= zp else pp for i in range(num_chunks))

    assert sum(chunks) == num_items
    return chunks


def generate_chunks(
    num_items: int,
    num_chunks: Optional[int] = None,
    chunks: Optional[int] = None,
    start: int = 0,
) -> Generator[tuple[int, int], None, None]:
    """
    Generate start and end indices for each chunks of equal sized chunks.

    Parameters
    ----------
    num_items: int
        The integer to split.
    num_chunks: int
        The number integers n will be split into.
    chunks: int
        The size of each chunk.
    start: int
        The starting index.

    Yields
    ------
    tuple of int
        The start and end indices of the current chunk.
    """
    for batch in equal_sized_chunks(num_items, num_chunks, chunks):
        if num_items == 0:
            break

        end = start + batch

        yield start, end
        start = end


def _effective_free_gpu_memory() -> int | None:
    """
    Free memory of the current GPU in bytes, counting the blocks CuPy's memory pool
    holds without using them, or None when CuPy is not installed or sees no device.
    """
    try:
        import cupy as cp
    except ImportError:
        return None

    if _visible_gpu_count(cp) == 0:
        return None

    pool = cp.get_default_memory_pool()

    # CUDA-reported free memory alone understates what is actually
    # available on any workload that calls this more than once:
    # CuPy's pool never returns freed blocks to the driver (no
    # free_all_blocks() call here), so once the pool has grown to
    # its steady-state size -- typically within the first handful
    # of chunks -- cp.cuda.Device().mem_info()'s free figure gets
    # stuck at that reservation's residual gap to total VRAM,
    # forever, regardless of how much of that reservation is idle
    # and reusable. Measured on a scan workload (8000x8000 grid,
    # 5 batches): after batch 1 grew the pool to ~20.9 GB reserved,
    # every subsequent batch read the *same* ~3.9 GB CUDA-free
    # figure even though ~11.4 GB of that reservation was sitting
    # in the pool's own idle cache (pool.free_bytes()) the whole
    # time -- collapsing chunk_size to 1 (the worst case) for the
    # rest of the run despite ~15 GB of real headroom. Adding the
    # pool's idle cache back in avoids that: it does not need
    # free_all_blocks() (no driver round-trip, no risk of evicting
    # blocks another concurrent allocation still wants) because
    # CuPy already tracks exactly how much of its own reservation
    # is currently unused.
    free_mem, total_mem = cp.cuda.Device().mem_info

    # Cross-check against pool live usage. This guards the rare
    # case where dead blocks were released by someone else (e.g.
    # cuFFT plan cache eviction), making free_mem higher than the
    # live-data picture suggests.
    return min(free_mem + pool.free_bytes(), total_mem - pool.used_bytes())


def validate_slice_chunk_size(chunk_size: int | str) -> int | str:
    """
    Check the number of potential slices in a chunk: a positive integer, or
    ``"auto"`` for the size ``estimate_potential_chunk_size`` gives.

    Raises
    ------
    ValueError
        For anything else, a bool and ``"AUTO"`` included.
    """
    if isinstance(chunk_size, str) and chunk_size == "auto":
        return chunk_size

    if (
        isinstance(chunk_size, Integral)
        and not isinstance(chunk_size, bool)
        and chunk_size > 0
    ):
        return chunk_size

    raise ValueError(
        "the number of slices in a chunk must be a positive integer or "
        f"'auto', got {chunk_size!r}"
    )


def estimate_potential_chunk_size(
    slice_shape: tuple[int, ...],
    device: str = "cpu",
    dtype: np.dtype = None,
) -> int:
    """
    Estimate the number of potential slices that fit in the memory budget.

    This function calculates how many slices can be held simultaneously in one
    chunk of a potential built in chunks: a dask chunk along the slice axis of a
    lazy ``build(max_batch="auto")``, and a chunk of ``generate_chunked_slices()``.
    A lazy multislice joins the chunks of a lazily built potential into one array,
    as it does a single chunk, so only ``generate_chunked_slices()`` bounds the
    memory of a multislice.

    On GPU the per-slice cost accounts for CuPy memory pool fragmentation —
    the pool may hold large contiguous blocks for live arrays (waves, probes)
    that prevent new allocations even when total free bytes suffice.  The
    effective per-slice cost under fragmentation is empirically ~2× the raw
    slice size, measured from real peak pool usage (not just pool
    reservation, which can massively overshoot real need — see the comment
    below) on an 8000×8000 grid: a fixed chunk_size=15 held live usage to a
    stable ~0.31–0.38 GB per slice (~1.2–1.5× raw) across three separate
    rotations of a real multislice run.  2× keeps a real margin above that
    measured cost rather than tracking it exactly, since it is only
    validated at one grid size and workload shape.

    On CPU there is no pool fragmentation and system RAM is typically
    abundant.  The default is therefore to place the entire potential in
    a single chunk (no chunking), matching pre-chunking behaviour.  Set
    ``potential.slice-chunk-size`` in the configuration to a positive
    integer to enable CPU chunking when memory is genuinely limited; the values
    the key takes are described in ``abtem/core/abtem.yaml``.

    On GPU the budget uses the CUDA-reported free memory plus the idle blocks
    of CuPy's memory pool, capped by the total memory minus the pool's live
    blocks (see ``_effective_free_gpu_memory``), without calling
    ``free_all_blocks()`` first. Falls back to ``dask.chunk-size-gpu`` when
    CuPy is not installed or sees no device.

    Parameters
    ----------
    slice_shape : tuple of int
        The shape of what one slice allocates: the number of grid points
        (y, x), preceded by the length of a component axis for a field with
        components, and by the shape of the ensemble axes when a chunk holds
        every member of an ensemble.
    device : str
        The device ('cpu' or 'gpu').
    dtype : numpy.dtype, optional
        The dtype of the potential array. If None, uses float32.

    Returns
    -------
    int
        The estimated number of slices that fit in memory.
    """
    from abtem.core.utils import get_dtype

    if dtype is None:
        dtype = np.dtype(get_dtype(complex=False))

    setting = config.get("potential.slice-chunk-size", "auto")
    if not (isinstance(setting, str) and setting.lower() == "auto"):
        try:
            chunk_size = int(setting)
        except (TypeError, ValueError, OverflowError):
            chunk_size = 0
        if chunk_size > 0:
            return chunk_size
        warnings.warn(
            "configuration 'potential.slice-chunk-size' must be a positive integer "
            f"or 'auto', got {setting!r}; using 'auto'",
            UserWarning,
            stacklevel=2,
        )

    slice_bytes = int(np.prod(slice_shape)) * dtype.itemsize

    if device == "gpu":
        # Deliberately no Bluestein-overhead factor here, unlike the sibling
        # estimate_scan_batch_size.  Every FFT that touches a potential slice
        # is a single, unbatched 2D transform: build() and generate_slices()
        # emit one slice at a time (see _FieldBuilder.build), the projection
        # integrals in integrals.py transform a bare (ny, nx) array, and
        # multislice_step bandlimits one transmission function per step.  The
        # cuFFT workspace for those transforms is therefore constant in
        # chunk_size, while effective_per_slice below is multiplied by it --
        # folding an FFT-unfriendliness factor in would halve the chunk on a
        # Bluestein grid to pay for a cost that does not grow with it.  The
        # probe batch is the only quantity whose FFT is batched over the
        # dimension being sized, which is why the factor belongs to
        # estimate_scan_batch_size alone.  What residual Bluestein cost there
        # is (one cached plan) this function already sees: it runs at
        # computation time and reads the live free-VRAM figure below.
        effective_free = _effective_free_gpu_memory()

        # Per-slice cost: output array (1×) + transmission function
        # (2×) + build temporaries (FFTs, Gaussian integrals) +
        # propagation FFT workspace, once assumed at 5× (originally 8×)
        # to cover all of that simultaneously. Instrumenting real peak
        # pool.used_bytes() during a fixed chunk_size=15 run (not just
        # the pool's total reservation, which includes a large amount
        # of idle over-provisioned cache that is never actually live at
        # once) showed real cost around 1.2-1.5× raw slice_bytes, fairly
        # stable across rotations -- those build/propagation
        # temporaries are evidently freed and reused within a chunk
        # rather than staying simultaneously resident with each other.
        # 2× keeps real margin above that measured figure.
        #
        # Budget: 35 % of effective-free VRAM at computation time.
        # At this point the probe batch is already resident, so
        # effective_free is already reduced by the probe allocation.
        # Together with the 40 % claimed by estimate_scan_batch_size
        # at graph-construction time, the joint budget is
        # 40 % + 35 % × (1 − probe_fraction) ≈ 73 %, leaving 27 %
        # headroom.  (estimate_scan_batch_size uses effective_free too,
        # so both estimates operate on the same VRAM picture.)
        effective_per_slice = slice_bytes * 2
        if effective_free is None:
            budget_bytes = parse_bytes(config.get("dask.chunk-size-gpu", "512 MB"))
        else:
            budget_bytes = int(effective_free * 0.35)
    else:
        # On CPU, system RAM is typically abundant and there is no
        # memory-pool fragmentation.  The default is therefore to place
        # the entire potential in a single chunk (no chunking), matching
        # the pre-chunking behaviour.  The potential.slice-chunk-size
        # config key (checked above) allows an explicit override when
        # memory is genuinely limited.
        return 4096

    chunk_size = max(1, int(budget_bytes / effective_per_slice))

    return min(chunk_size, 4096)


def _nearest_power_of_two(n: int) -> int:
    """Round n to the nearest power of two.

    Prefers the *upper* power when it fits within 25 % of the raw estimate
    (i.e. when ``ceil_pot <= n * 1.25``).  This lets the auto-sizing snap
    to GPU-friendly batch sizes (8, 16, 32, 64 …) without meaningfully
    exceeding the VRAM budget, since the raw estimate already uses only
    50 % of free VRAM as headroom.

    Notes
    -----
    59 → 64  (int(59 * 1.25) = 73;  64 ≤ 73,  use upper)
    14 → 16  (int(14 * 1.25) = 17;  16 ≤ 17,  use upper)
    20 → 16  (int(20 * 1.25) = 25;  32 > 25,  use lower)
    """
    if n <= 1:
        return 1
    floor_pot = 1 << (n.bit_length() - 1)   # largest power of two ≤ n
    ceil_pot = floor_pot << 1                # smallest power of two ≥ n
    if n == floor_pot:
        return n                             # already a power of two
    if ceil_pot <= int(n * 1.25):
        return ceil_pot
    return floor_pot


def _ceil_to_multiple(n: int, multiple: int) -> int:
    """Round n UP to the next multiple of ``multiple``.

    Not `_nearest_power_of_two`: that one rounds *down* when the next power
    of two would overshoot by more than 25 %, which is safe for a VRAM
    budget (its only current caller) but would silently drop items for a
    batch bucket, where every item must be kept. This one never rounds
    down, so bucketing a real batch this way pads, never truncates.
    """
    if n <= 0:
        return 0
    return -(-n // multiple) * multiple


def estimate_scan_batch_size(
    gpts: tuple[int, int],
    dtype,
    device: str,
) -> int:
    """
    Estimate the maximum number of probe wavefunctions per scan batch.

    For GPU, queries free CUDA memory at graph-construction time and
    allocates up to half of it for probe wavefunctions. This is
    intentionally generous because ``estimate_potential_chunk_size`` is
    called at *computation* time (inside ``generate_chunked_slices``) when
    the probe batch is already resident in VRAM; it therefore sees the
    reduced free memory and sizes the potential chunk to fit in what
    remains. The two estimates are thus naturally coordinated without
    requiring explicit cross-referencing.

    The raw estimate is rounded to the nearest power of two (preferring
    the upper power when within 25 % headroom) so that batch sizes snap
    to GPU-friendly values such as 8, 16, 32, 64.

    For CPU, and for GPU without CuPy or a visible device, falls back to the
    ``dask.chunk-size`` or ``dask.chunk-size-gpu`` configuration key.

    Parameters
    ----------
    gpts : tuple of int
        Spatial grid size ``(ny, nx)`` of each probe wavefunction.
    dtype : dtype-like
        Wavefunction dtype (typically ``complex64``).
    device : str
        ``"gpu"`` or ``"cpu"``.

    Returns
    -------
    int
        Maximum number of probe wavefunctions per batch (≥ 1).
    """
    per_probe_bytes = int(np.prod(gpts)) * np.dtype(dtype).itemsize

    if device == "gpu":
        # ``gpts`` is the wavefunction grid every probe lives on, not the scan
        # grid: the scan positions form the FFT *batch* dimension, so only the
        # transform lengths (ny, nx) decide whether cuFFT falls back to
        # Bluestein.  The radix check cannot fail and needs no GPU.
        from abtem.core.fft import is_fast_fft_size

        overhead = 6
        if not all(is_fast_fft_size(n) for n in gpts):
            overhead = 12

        effective_free = _effective_free_gpu_memory()

        if effective_free is None:
            chunk_bytes = _chunk_bytes("gpu")
        else:
            # Allocate up to 50 % of effective VRAM for probe-batch overhead.
            # A 6× overhead factor accounts for transient copies during
            # transmission-function multiply, FFT workspaces, and cuFFT plan
            # buffers.  Empirically: 4096² uses ~756 MB/probe (5.6× raw
            # wavefunction), 2048² uses ~147 MB/probe (4.4×).  Those numbers
            # hold for fast-radix grids; a grid length with a prime factor
            # larger than 7 pushes cuFFT onto the Bluestein algorithm, whose
            # power-of-two-padded internal buffers roughly double the
            # transient footprint (observed >13× raw per probe on a
            # 2623×2271 complex128 grid), so the factor is doubled there.
            #
            # estimate_potential_chunk_size runs at *computation* time, when
            # the probe batch is already resident; it sees the reduced free
            # memory and sizes the potential chunk to fit in what remains.
            # Both functions use the same pool-aware effective_free so
            # the two estimates operate on a consistent VRAM picture.
            probe_budget = int(effective_free * 0.50)
            per_probe_effective = max(1, int(per_probe_bytes * overhead))
            n_probes = max(1, probe_budget // per_probe_effective)
            return _nearest_power_of_two(n_probes)
    else:
        chunk_bytes = _chunk_bytes("cpu")

    return max(1, chunk_bytes // max(1, per_probe_bytes))
