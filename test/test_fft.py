"""Tests for FFT helpers, in particular fast-radix transform-size handling."""

import threading
import warnings

import numpy as np
import pytest

from utils import devices, gpu, lazy_params, requires_gpu, si_cubic_atoms

import abtem
from abtem.core import config
from abtem.core import fft as abtem_fft
from abtem.core.fft import (
    _warn_slow_fft_size,
    _warned_slow_fft_shapes,
    is_fast_fft_size,
    next_fast_fft_size,
)


@pytest.mark.parametrize(
    "n, expected",
    [
        (1, True),
        (2048, True),  # 2^11
        (2625, True),  # 3 * 5^3 * 7
        (2688, True),  # 2^7 * 3 * 7
        (2304, True),  # 2^8 * 3^2
        (2623, False),  # 43 * 61 -> Bluestein
        (2271, False),  # 3 * 757 -> Bluestein
        (11, False),
        (0, False),
    ],
)
def test_is_fast_fft_size(n, expected):
    assert is_fast_fft_size(n) is expected


@pytest.mark.parametrize(
    "n, expected",
    [
        (1, 1),
        (2048, 2048),  # already fast
        (2623, 2625),  # 3 * 5^3 * 7
        (2271, 2304),  # 2^8 * 3^2
    ],
)
def test_next_fast_fft_size(n, expected):
    assert next_fast_fft_size(n) == expected


def test_warn_slow_fft_size_warns_once_per_shape():
    _warned_slow_fft_shapes.clear()
    with pytest.warns(UserWarning, match="Bluestein"):
        _warn_slow_fft_size((4, 2623, 2271))
    # memoized: the same shape does not warn again
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_slow_fft_size((4, 2623, 2271))


def test_warn_slow_fft_size_silent_for_fast_shapes():
    # Large enough to clear the size gate, so it is the fastness check that
    # has to keep this silent: 2048 = 2**11, 2100 = 2**2 * 3 * 5**2 * 7.
    _warned_slow_fft_shapes.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_slow_fft_size((2048, 2048))
        _warn_slow_fft_size((2100, 2100))


def test_warn_slow_fft_size_memoizes_only_warned_shapes():
    # The memo exists to warn once per shape, so it must not accumulate an
    # entry for every distinct shape the GPU ever transforms -- and a run on a
    # fast grid must not take the lock on the FFT hot path at all.
    _warned_slow_fft_shapes.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in (2048, 2100, 2160, 2187, 2240):  # all fast, all large
            _warn_slow_fft_size((n, n))
        assert not _warned_slow_fft_shapes

        _warn_slow_fft_size((1031, 1033))  # slow and large: recorded
        assert _warned_slow_fft_shapes == {(1031, 1033)}


def test_warn_slow_fft_size_uses_the_transformed_axes():
    # fftn over all axes of a 3D structure-factor grid (Bloch waves) must
    # report every transformed length, not just the trailing two; and the
    # "set gpts instead of the sampling" remedy does not apply to that grid,
    # which follows from g_max and the cell.
    _warned_slow_fft_shapes.clear()
    with pytest.warns(UserWarning, match=r"FFT size 133 x 133 x 523") as record:
        _warn_slow_fft_size((133, 133, 523), "fftn", {})
    assert "gpts" not in str(record[0].message)

    # A leading slow axis is invisible when only shape[-2:] is inspected.
    _warned_slow_fft_shapes.clear()
    with pytest.warns(UserWarning, match=r"FFT size 1031 x 2048 x 2048"):
        _warn_slow_fft_size((1031, 2048, 2048), "fftn", {})

    # 2D transforms keep the gpts remedy.
    _warned_slow_fft_shapes.clear()
    with pytest.warns(UserWarning, match="setting gpts explicitly"):
        _warn_slow_fft_size((4, 2623, 2271), "fft2", {})


def test_transform_lengths_ignores_batch_axes_and_tolerates_none_in_s():
    from abtem.core.fft import _transform_lengths

    assert _transform_lengths((32, 652, 652), "fft2", {}) == (652, 652)
    assert _transform_lengths((133, 133, 523), "fftn", {}) == (133, 133, 523)
    assert _transform_lengths((4, 2623, 2271), "fftn", {"axes": (0, 1)}) == (4, 2623)
    assert _transform_lengths((8, 64), "fft", {}) == (64,)
    # `s` overrides the array lengths; None entries keep theirs. A raise here
    # would break the transform itself, not merely skip a diagnostic.
    assert _transform_lengths((4, 64, 64), "fftn", {"s": (None, 32, 32)}) == (4, 32, 32)


def test_warn_slow_fft_size_silent_for_small_shapes():
    """Small transforms (e.g. interpolated measurements) never warn, even when
    their lengths would force the Bluestein path."""
    _warned_slow_fft_shapes.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_slow_fft_size((36, 29))
        _warn_slow_fft_size((4, 11, 20))


def test_fast_fft_sizes_stricter_than_scipy():
    # scipy.fft.next_fast_len targets pocketfft (radix kernels up to 11) and
    # returns 11-smooth lengths; cuFFT's documented fast path is 7-smooth.
    # These helpers must stay 7-smooth or GPU grids regress to Bluestein.
    import scipy.fft

    assert scipy.fft.next_fast_len(121, real=False) == 121  # 11**2: fine for scipy
    assert not is_fast_fft_size(121)
    assert next_fast_fft_size(121) == 125  # 5**3

    assert scipy.fft.next_fast_len(4619, real=False) == 4620  # contains 11
    assert next_fast_fft_size(4619) == 4704  # 2**5 * 3 * 7**2

    # Where the sets agree, results agree (the PR's own headline case).
    assert scipy.fft.next_fast_len(2623, real=False) == next_fast_fft_size(2623) == 2625


def test_fast_fft_sizes_agree_with_cupy():
    # CuPy made the same call for the same reason: cupyx.scipy.fft.next_fast_len
    # is 7-smooth, and its docstring notes it deliberately differs from scipy
    # ("pocketfft's prime factors are different from cuFFT's"). Pin the
    # agreement so drift on either side fails loudly.
    cupyx_fft = pytest.importorskip("cupyx.scipy.fft")

    for n in (2, 11, 13, 121, 169, 335, 2623, 4619, 10007):
        assert cupyx_fft.next_fast_len(n) == next_fast_fft_size(n)


def test_warn_slow_fft_size_thread_safe():
    # _fft_dispatch runs concurrently in dask worker threads; the warn-once
    # bookkeeping must not double-warn when threads race on a new shape.
    import threading
    import time
    from unittest import mock

    from abtem.core import fft as abtem_fft

    shape = (1031, 1033)  # both prime, > 1024*1024 elements

    class SlowMembershipSet(set):
        """Widens the check-then-add window so an unlocked race is certain."""

        def __contains__(self, item):
            # Sleep AFTER reading membership, so every racing thread observes
            # the same "not present" answer and an unlocked check-then-add
            # really does double-warn.
            present = super().__contains__(item)
            time.sleep(0.01)
            return present

    calls = []
    barrier = threading.Barrier(8)

    def worker():
        barrier.wait()
        _warn_slow_fft_size(shape)

    with mock.patch.object(
        abtem_fft, "_warned_slow_fft_shapes", SlowMembershipSet()
    ), mock.patch.object(
        abtem_fft.warnings, "warn", side_effect=lambda *a, **k: calls.append(a)
    ):
        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert len(calls) == 1


@requires_gpu
def test_cufft_cache_auto_resolves_device_relative():
    cp = pytest.importorskip("cupy")

    from abtem.core import config
    from abtem.core import fft as abtem_fft

    expected = cp.cuda.Device().mem_info[1] // 4

    abtem_fft._reset_cufft_cache_state()
    with config.set({"cupy.fft-cache-size": "auto"}):
        abtem_fft._configure_cufft_cache()
        assert getattr(abtem_fft._CUFFT_CACHE_STATE, "token", None) is not None
        assert abtem_fft._CUFFT_CACHE_STATE.limit == expected
        assert cp.fft.config.get_plan_cache().get_memsize() == expected

    # -1 must still mean unlimited (no memsize bound applied).
    abtem_fft._reset_cufft_cache_state()
    with config.set({"cupy.fft-cache-size": -1}):
        abtem_fft._configure_cufft_cache()
        assert abtem_fft._CUFFT_CACHE_STATE.limit == -1


@requires_gpu
def test_oversized_plan_bypasses_cache():
    cp = pytest.importorskip("cupy")

    from abtem.core import fft as abtem_fft

    calls = []

    def fake_fft(x, **kwargs):
        calls.append(cp.fft.config.get_plan_cache().get_size())
        if len(calls) == 1:
            raise RuntimeError("The plan memsize is too large.")
        return x

    abtem_fft._warned_plan_cache_bypass = False
    x = cp.zeros((2, 8, 8), dtype="complex64")
    with pytest.warns(UserWarning, match="uncached"):
        out = abtem_fft._cupy_fft_with_cache_fallback(fake_fft, x)

    assert out is x
    assert len(calls) == 2
    assert calls[1] == 0  # the retry ran with the cache disabled
    assert cp.fft.config.get_plan_cache().get_size() > 0  # and it was restored


def test_unrelated_runtime_error_propagates():
    # No CuPy needed: an unrelated error is re-raised before the fallback
    # touches the CuPy plan cache.
    from abtem.core import fft as abtem_fft

    def fake_fft(x, **kwargs):
        raise RuntimeError("something else entirely")

    with pytest.raises(RuntimeError, match="something else"):
        abtem_fft._cupy_fft_with_cache_fallback(fake_fft, object())


@requires_gpu
def test_cufft_cache_config_edge_values():
    cp = pytest.importorskip("cupy")

    from abtem.core import config
    from abtem.core import fft as abtem_fft

    cache = cp.fft.config.get_plan_cache()

    # -1 must undo an earlier bound (the oversized-plan warning recommends it).
    abtem_fft._reset_cufft_cache_state()
    with config.set({"cupy.fft-cache-size": "auto"}):
        abtem_fft._configure_cufft_cache()
        assert cache.get_memsize() > 0
    abtem_fft._reset_cufft_cache_state()
    with config.set({"cupy.fft-cache-size": -1}):
        abtem_fft._configure_cufft_cache()
        assert cache.get_memsize() == -1

    # null means "no bound" rather than crashing.
    abtem_fft._reset_cufft_cache_state()
    with config.set({"cupy.fft-cache-size": None}):
        abtem_fft._configure_cufft_cache()
        assert cache.get_memsize() == -1

    # A positive bound re-enables a previously disabled cache.
    abtem_fft._reset_cufft_cache_state()
    with config.set({"cupy.fft-cache-size": "0 MB"}):
        abtem_fft._configure_cufft_cache()
        assert cache.get_size() == 0
    abtem_fft._reset_cufft_cache_state()
    with config.set({"cupy.fft-cache-size": "1 GB"}):
        abtem_fft._configure_cufft_cache()
        assert cache.get_size() > 0
        assert cache.get_memsize() == 10**9

    # Restore the shipped default for subsequent tests.
    abtem_fft._reset_cufft_cache_state()
    abtem_fft._configure_cufft_cache()


@requires_gpu
def test_plan_cache_entry_limit():
    cp = pytest.importorskip("cupy")

    from abtem.core import config
    from abtem.core import fft as abtem_fft

    cache = cp.fft.config.get_plan_cache()

    try:
        # CuPy's own default of 16 thrashes for varying batch shapes.
        cache.set_size(16)
        abtem_fft._reset_cufft_cache_state()
        with config.set({"cupy.fft-cache-entries": 64}):
            abtem_fft._configure_cufft_cache()
            assert cache.get_size() == 64

        # Raised, never lowered: an externally tuned larger cache is kept.
        cache.set_size(256)
        abtem_fft._reset_cufft_cache_state()
        with config.set({"cupy.fft-cache-entries": 64}):
            abtem_fft._configure_cufft_cache()
            assert cache.get_size() == 256

        # Invalid or opt-out values leave the entry count alone; they must
        # never raise, as this runs ahead of every GPU FFT dispatch.
        for bad in (None, -1, "not-a-number"):
            cache.set_size(32)
            abtem_fft._reset_cufft_cache_state()
            with config.set({"cupy.fft-cache-entries": bad}):
                abtem_fft._configure_cufft_cache()
                assert cache.get_size() == 32, f"entries={bad!r}"

        # Disabling the cache still wins over the entry count.
        abtem_fft._reset_cufft_cache_state()
        with config.set(
            {"cupy.fft-cache-size": "0 MB", "cupy.fft-cache-entries": 64}
        ):
            abtem_fft._configure_cufft_cache()
            assert cache.get_size() == 0
    finally:
        # Reapply the process configuration whatever happened above.
        abtem_fft._reset_cufft_cache_state()
        abtem_fft._configure_cufft_cache()


pyfftw = abtem_fft.pyfftw
requires_pyfftw = pytest.mark.skipif(
    pyfftw is None, reason="CachedFFTWConvolution needs pyfftw"
)


def _convolution_reference(array, kernel):
    """The convolution ``CachedFFTWConvolution`` computes, via numpy."""
    return np.fft.ifft2(np.fft.fft2(array.astype(np.complex128)) * kernel)


def _random_convolution_inputs(rng, batch=3, gpts=32, dtype=np.complex64):
    real = np.dtype(dtype).type(0).real.dtype
    array = (
        rng.random((batch, gpts, gpts), dtype=real)
        + 1j * rng.random((batch, gpts, gpts), dtype=real)
    ).astype(dtype)
    kernel = (
        rng.random((gpts, gpts), dtype=real)
        + 1j * rng.random((gpts, gpts), dtype=real)
    ).astype(dtype)
    return array, kernel


@pytest.fixture
def count_fftw_plans(monkeypatch):
    """Count the pyfftw plans built while the fixture is active."""
    built = []
    original = abtem_fft._new_fftw_object

    def counted(array, name, flags=(), **kwargs):
        built.append(name)
        return original(array, name, flags=flags, **kwargs)

    monkeypatch.setattr(abtem_fft, "_new_fftw_object", counted)
    return built


@requires_pyfftw
def test_cached_fftw_convolution_reuses_plans(count_fftw_plans):
    # The plan pair must be built once and then reused. Regression test: the
    # shape was compared against an attribute that was never assigned, so every
    # call rebuilt both plans (and zeroed a scratch array the size of the input).
    rng = np.random.default_rng(0)
    convolution = abtem_fft.CachedFFTWConvolution()

    for _ in range(4):
        array, kernel = _random_convolution_inputs(rng)
        convolution(array.copy(), kernel, True)

    assert len(count_fftw_plans) == 2


@pytest.mark.parametrize("overwrite_x", [True, False])
@requires_pyfftw
def test_cached_fftw_convolution_correct_on_a_cache_hit(overwrite_x):
    # A cached plan still points at the previous call's buffer, so a hit is only
    # correct if the plans are re-pointed at the current array every call.
    #
    # Note: this also passes unmodified against the pre-fix code, since
    # "rebuild from scratch on every call" trivially satisfies "plan matches
    # the current buffer" -- there is no cache there to get wrong. It still
    # guards a real invariant of the fixed implementation.
    rng = np.random.default_rng(1)
    convolution = abtem_fft.CachedFFTWConvolution()

    for _ in range(4):
        array, kernel = _random_convolution_inputs(rng)
        source = array.copy()

        result = convolution(source, kernel, overwrite_x)

        expected = _convolution_reference(array, kernel)
        assert np.allclose(result, expected, atol=1e-6)
        if not overwrite_x:
            assert np.array_equal(source, array)


@pytest.mark.parametrize("changed", ["shape", "dtype"])
@requires_pyfftw
def test_cached_fftw_convolution_replans_on_layout_change(changed, count_fftw_plans):
    # A plan is tied to the dtype, shape and strides it was made for --
    # ``update_arrays`` raises otherwise -- so each must invalidate the cache.
    #
    # Note: this also passes unmodified against the pre-fix code, since a
    # shape/dtype change there triggers a rebuild anyway (every call does).
    # It still guards a real invariant of the fixed implementation.
    rng = np.random.default_rng(2)
    convolution = abtem_fft.CachedFFTWConvolution()

    array, kernel = _random_convolution_inputs(rng)
    convolution(array.copy(), kernel, True)
    assert len(count_fftw_plans) == 2

    if changed == "shape":
        array, kernel = _random_convolution_inputs(rng, gpts=64)
    else:
        array, kernel = _random_convolution_inputs(rng, dtype=np.complex128)

    result = convolution(array.copy(), kernel, True)

    assert len(count_fftw_plans) == 4
    assert np.allclose(result, _convolution_reference(array, kernel), atol=1e-6)


@requires_pyfftw
def test_cached_fftw_convolution_is_thread_safe():
    # A plan points at exactly one buffer, so threads sharing a plan pair would
    # transform each other's arrays. Each thread must get its own pair.
    convolution = abtem_fft.CachedFFTWConvolution()
    failures = []

    def worker(seed):
        rng = np.random.default_rng(seed)
        array, kernel = _random_convolution_inputs(rng, gpts=64)
        expected = _convolution_reference(array, kernel)
        for _ in range(25):
            result = convolution(array.copy(), kernel, True)
            if not np.allclose(result, expected, atol=1e-6):
                failures.append(seed)

    threads = [threading.Thread(target=worker, args=(seed,)) for seed in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not failures


@requires_pyfftw
def test_cached_fftw_convolution_result_is_independent_of_buffer_alignment():
    """The numbers must not depend on where the input buffer happens to land.

    Regression test: keying the plan flags off the input's alignment made the
    convolution pick ``FFTW_UNALIGNED`` codelets for some buffers and aligned
    ones for others. Those differ by ~1e-7 relative, so two runs that differed
    only in how arrays had been allocated -- e.g. the same multislice with a
    different potential chunk size -- stopped agreeing.
    """
    rng = np.random.default_rng(3)
    array, kernel = _random_convolution_inputs(rng, gpts=64)

    # a buffer deliberately offset inside a larger allocation: still contiguous
    # and still C-ordered, but not necessarily aligned for SIMD
    spare = np.empty(array.size + 1, dtype=array.dtype)
    offset = spare[1:].reshape(array.shape)
    offset[...] = array
    assert offset.strides == array.strides

    convolution = abtem_fft.CachedFFTWConvolution()
    aligned_result = convolution(array.copy(), kernel, True)
    offset_result = convolution(offset, kernel, True)

    assert np.array_equal(aligned_result, offset_result), (
        "convolution result depends on input buffer alignment"
    )


def _copy_at_byte_offset(array, offset):
    """A C-contiguous copy of ``array`` starting ``offset`` bytes past a 64-byte
    boundary. At ``offset=16`` it is aligned as malloc guarantees, but not for
    FFTW's SIMD codelets wherever ``pyfftw.simd_alignment`` is 32 (x86 AVX). On
    Apple Silicon ``simd_alignment`` is 4 and every buffer counts as aligned, so
    there the tests using this pass trivially; they bite on x86 (CI)."""
    raw = pyfftw.empty_aligned(array.nbytes + 64, dtype=np.uint8, n=64)
    copy = raw[offset : offset + array.nbytes].view(array.dtype).reshape(array.shape)
    copy[...] = array
    return copy


def _assert_misaligned_for_fftw(array):
    if pyfftw.simd_alignment > 16:
        assert not pyfftw.is_byte_aligned(array)


@requires_pyfftw
@pytest.mark.parametrize("overwrite_x", [True, False])
@pytest.mark.parametrize("func", ["fft2", "ifft2"])
def test_fftw_result_is_independent_of_buffer_alignment(func, overwrite_x):
    """The numbers must not depend on where the input buffer happens to land.

    Regression test: ``get_fftw_object`` planned for the buffer it was given, and
    pyfftw makes an ``FFTW_UNALIGNED`` plan, which rounds differently (~1e-7
    relative), for a buffer that is only 16-byte aligned. Two builds of the same
    frozen-phonon configuration then differed in the last bit depending on where
    malloc had placed a buffer, failing CI intermittently on x86.
    """
    rng = np.random.default_rng(7)
    array, _ = _random_convolution_inputs(rng, gpts=64)
    aligned = _copy_at_byte_offset(array, 0)
    offset = _copy_at_byte_offset(array, 16)
    _assert_misaligned_for_fftw(offset)

    transform = getattr(abtem_fft, func)
    with config.set({"fft": "fftw"}):
        expected = transform(aligned, overwrite_x=overwrite_x)
        result = transform(offset, overwrite_x=overwrite_x)

    assert np.array_equal(result, expected), (
        f"FFTW {func} result depends on input buffer alignment"
    )
    reference = getattr(np.fft, func)(array.astype(np.complex128))
    assert np.allclose(result, reference, atol=1e-4)
    if not overwrite_x:
        assert np.array_equal(offset, array)


@requires_pyfftw
@pytest.mark.parametrize("name", ["fft2", "ifft2"])
def test_fftw_plans_for_an_unaligned_buffer_as_for_an_aligned_one(name):
    """An unaligned buffer is aligned by copying, never given its own plan."""
    rng = np.random.default_rng(8)
    array, _ = _random_convolution_inputs(rng, gpts=48)
    offset = _copy_at_byte_offset(array, 16)
    _assert_misaligned_for_fftw(offset)

    aligned_plan = abtem_fft.get_fftw_object(_copy_at_byte_offset(array, 0), name)
    offset_plan = abtem_fft.get_fftw_object(offset, name)

    assert offset_plan.flags == aligned_plan.flags
    assert offset_plan.simd_aligned == aligned_plan.simd_aligned


@requires_pyfftw
@pytest.mark.parametrize("gpts", [4, 6, 8, 12])
def test_cached_fftw_convolution_plans_for_an_aligned_buffer(gpts):
    """The scratch array a plan is made with must be aligned too.

    Regression test: it came from ``np.zeros_like``, so whenever malloc placed it
    16- rather than 32-byte aligned (likely for the small arrays here) the
    cached plans were ``FFTW_UNALIGNED``, and every convolution in that thread
    rounded differently from a thread whose scratch array had landed aligned.
    """
    rng = np.random.default_rng(9)
    array, kernel = _random_convolution_inputs(rng, batch=1, gpts=gpts)
    reference = pyfftw.FFTW(
        *(2 * (_copy_at_byte_offset(array, 0),)),
        axes=(-2, -1),
        flags=(config.get("fftw.planning_effort"),),
    )

    convolution = abtem_fft.CachedFFTWConvolution()
    convolution(_copy_at_byte_offset(array, 16), kernel, True)

    for plan in convolution._local.cached[1].values():
        assert plan.simd_aligned == reference.simd_aligned


@requires_pyfftw
@pytest.mark.parametrize("func", ["fft2", "ifft2"])
def test_fftw_transforms_a_non_contiguous_array_in_place(func):
    # A strided view is copied to the aligned C-contiguous layout the plans are
    # made for, so the caller's array is left alone and the result is returned.
    rng = np.random.default_rng(10)
    array, _ = _random_convolution_inputs(rng, gpts=64)
    view = array[:, ::2, :].transpose(0, 2, 1)
    before = view.copy()

    with config.set({"fft": "fftw"}):
        result = getattr(abtem_fft, func)(view, overwrite_x=True)

    reference = getattr(np.fft, func)(before.astype(np.complex128))
    assert np.allclose(result, reference, atol=1e-4)
    assert np.array_equal(view, before)


def _aligned_with_strides_numpy_calls_contiguous(kind):
    """An aligned complex64 array on a 48 by 40 grid (unequal, so a swapped axis
    fails) that NumPy flags `c_contiguous` although its strides are not the C
    strides of its shape: a view with a new axis of length 1 (stride 0), and a
    computed empty array (strides 0 under NumPy 2.4)."""
    from numpy.lib.stride_tricks import as_strided

    if kind == "length-1 axis":
        buffer = pyfftw.empty_aligned((48, 40), dtype=np.complex64)
        buffer[...] = np.random.default_rng(11).random((48, 40))
        array = buffer[None]
    else:
        buffer = pyfftw.empty_aligned((3, 48, 40), dtype=np.complex64)
        array = as_strided(buffer[:0], strides=(0, 0, 0))

    assert array.flags.c_contiguous
    assert pyfftw.is_byte_aligned(array)
    return array


_NUMPY_CONTIGUOUS_KINDS = ["length-1 axis", "length-0 axis"]


def _fftw_tolerance(reference):
    return 1e-4 * max(1.0, np.abs(reference).max(initial=0.0))


@requires_pyfftw
@pytest.mark.parametrize("kind", _NUMPY_CONTIGUOUS_KINDS)
@pytest.mark.parametrize("func", ["fft2", "ifft2"])
def test_fftw_transforms_an_array_numpy_flags_contiguous_with_other_strides(func, kind):
    """FFTW plans on C strides and `update_arrays` refuses others, which NumPy's
    `c_contiguous` flag does not tell apart for an axis of length 0 or 1. The
    FFTW path runs on the CPU, so the test pins no device."""
    array = _aligned_with_strides_numpy_calls_contiguous(kind)

    with config.set({"fft": "fftw"}):
        result = getattr(abtem_fft, func)(array, overwrite_x=True)

    reference = getattr(np.fft, func)(array.astype(np.complex128))
    assert result.shape == array.shape
    np.testing.assert_allclose(
        result, reference, rtol=0, atol=_fftw_tolerance(reference)
    )


@requires_pyfftw
def test_a_c_ordered_empty_array_is_passed_through_uncopied(monkeypatch):
    """An empty array with a zero-length axis ahead of others has the strides of
    `pyfftw.zeros_aligned`, which count that axis as 1. malloc places an empty
    array aligned in about half the runs; it is reported aligned here, so the run
    is deterministic. Device-independent: the FFTW path runs on the CPU."""
    array = pyfftw.zeros_aligned((3, 0, 48, 40), dtype=np.complex64)
    monkeypatch.setattr(abtem_fft.pyfftw, "is_byte_aligned", lambda *args: True)

    assert abtem_fft._fftw_aligned(array) is array


@devices
@pytest.mark.parametrize("func", ["fft2", "ifft2", "fftn", "ifftn"])
@pytest.mark.parametrize("shape", [(0, 4, 6), (3, 0, 4, 6)])
def test_an_fft_of_an_empty_array_is_empty_and_complex(device, func, shape):
    """CuPy and torch 2.14's MKL transforms raise for a transform of an array
    with a zero-length axis, batch axes included; the transformed axes are not
    empty here."""
    xp = abtem.core.backend.get_array_module(device)
    array = xp.zeros(shape, dtype=xp.complex64)

    result = getattr(abtem_fft, func)(array, axes=(-2, -1))

    assert result.shape == shape
    assert result.dtype == xp.complex64


@pytest.mark.parametrize("device", [gpu])
def test_an_fft_of_an_empty_array_with_an_explicit_size_reaches_the_backend(device):
    """An explicit `s` changes the output shape, so the empty shortcut leaves it
    to the backend: CuPy and torch 2.14's MKL transforms raise for the
    zero-length axis, and torch 2.15 returns an empty result of shape `s`."""
    xp = abtem.core.backend.get_array_module(device)
    array = xp.zeros((0, 4, 6), dtype=xp.complex64)

    try:
        result = abtem_fft.fft2(array, s=(5, 7))
    except (RuntimeError, ValueError):
        return
    assert result.shape == (0, 5, 7)


@requires_pyfftw
@pytest.mark.parametrize("kind", _NUMPY_CONTIGUOUS_KINDS)
def test_cached_fftw_convolution_of_an_array_numpy_flags_contiguous_with_other_strides(
    kind,
):
    """As the transforms above, for the convolution of the free-space propagator.
    Device-independent: the FFTW path runs on the CPU."""
    array = _aligned_with_strides_numpy_calls_contiguous(kind)
    kx = np.arange(48)[:, None] / 48
    ky = np.arange(40)[None, :] / 40
    kernel = np.exp(2j * np.pi * (kx + 2 * ky)).astype(np.complex64)

    result = abtem_fft.CachedFFTWConvolution()(array, kernel, overwrite_x=True)

    reference = _convolution_reference(array, kernel.astype(np.complex128))
    assert result.shape == array.shape
    np.testing.assert_allclose(
        result, reference, rtol=0, atol=_fftw_tolerance(reference)
    )


@requires_pyfftw
@lazy_params
def test_multislice_of_waves_sliced_to_no_positions_with_an_aligned_empty_array(
    lazy, monkeypatch
):
    """The multislice of waves sliced to no scan positions gives the empty result
    `fft: numpy` gives. malloc places an empty array unaligned in about half the
    runs, which `_fftw_aligned` copies; every empty array is reported aligned
    here, so the run is deterministic. Device-independent: the FFTW path runs on
    the CPU."""
    from abtem.core.axes import ScanAxis

    atoms = si_cubic_atoms()
    potential = abtem.Potential(atoms, gpts=(32, 40), slice_thickness=2)
    waves = abtem.Waves(
        np.ones((5, 4, 32, 40), dtype=np.complex64),
        energy=100e3,
        extent=tuple(np.diag(atoms.cell)[:2]),
        ensemble_axes_metadata=[
            ScanAxis(label="x", sampling=0.5),
            ScanAxis(label="y", sampling=0.4),
        ],
    )
    if lazy:
        waves = waves.ensure_lazy(chunks=(2, 3, -1, -1))
    is_byte_aligned = pyfftw.is_byte_aligned
    monkeypatch.setattr(
        abtem_fft.pyfftw,
        "is_byte_aligned",
        lambda array, *args: array.size == 0 or is_byte_aligned(array, *args),
    )

    def multislice(fft):
        with config.set({"fft": fft}):
            result = waves[2:2].multislice(potential)
            return result.compute() if lazy else result

    result = multislice("fftw")
    expected = multislice("numpy")

    assert result.shape == expected.shape == (0, 4, 32, 40)
    assert result.axes_metadata == expected.axes_metadata


@requires_pyfftw
def test_fftw_fftn_over_three_axes():
    """Wisdom must be made for the axes being transformed.

    Regression test: it was always made for the last two axes, so an ``fftn``
    over three never found its plan and fell back to ``pyfftw.builders``, which
    was not passed the axes either and transformed the batch axis too.
    """
    rng = np.random.default_rng(11)
    array = (rng.random((2, 6, 8, 10)) + 1j * rng.random((2, 6, 8, 10))).astype(
        np.complex64
    )
    axes = (-3, -2, -1)

    with config.set({"fft": "fftw"}):
        result = abtem_fft.fftn(array, axes=axes)
        plan = abtem_fft.get_fftw_object(array, "fftn", axes=axes)

    assert isinstance(plan, pyfftw.FFTW)
    assert np.allclose(result, np.fft.fftn(array, axes=axes), atol=1e-4)


@requires_pyfftw
@pytest.mark.parametrize("allow_fallback", [True, False])
def test_fftw_without_wisdom_falls_back_or_raises(monkeypatch, allow_fallback):
    # With no wisdom for a plan and none allowed to be made, `get_fftw_object`
    # builds a plan with `pyfftw.builders` if fallback is allowed, and else
    # raises. The fallback must transform the requested axes.
    pyfftw.forget_wisdom()
    monkeypatch.setattr(abtem_fft, "_new_fftw_object", lambda *a, **k: None)

    rng = np.random.default_rng(12)
    array = (rng.random((2, 6, 8, 10)) + 1j * rng.random((2, 6, 8, 10))).astype(
        np.complex64
    )
    offset = _copy_at_byte_offset(array, 16)
    axes = (-3, -2, -1)

    with config.set({"fftw.allow_fallback": allow_fallback}):
        if not allow_fallback:
            with pytest.raises(RuntimeError, match="No FFTW wisdom"):
                abtem_fft.get_fftw_object(offset, "fftn", axes=axes)
            return
        result = abtem_fft.get_fftw_object(offset, "fftn", axes=axes)()

    assert np.allclose(result, np.fft.fftn(array, axes=axes), atol=1e-4)


@requires_pyfftw
@pytest.mark.parametrize(
    "setting",
    [
        {"fftw.threads": 4},
        # conftest.py runs the tests with FFTW_ESTIMATE, so change it to MEASURE
        {"fftw.planning_effort": "FFTW_MEASURE"},
        {"fftw.planning_timelimit": 5},
    ],
    ids=["threads", "planning_effort", "planning_timelimit"],
)
def test_cached_fftw_convolution_respects_config_changes(setting, count_fftw_plans):
    """Caching must not pin the plans to the configuration of the first call.

    Every call re-read these settings before the plans were cached, so a
    ``config.set`` block took effect immediately. A plan built under the old
    configuration must not outlive it -- a user asking for more threads would
    otherwise keep getting plans made for the old count.
    """
    rng = np.random.default_rng(4)
    array, kernel = _random_convolution_inputs(rng)
    convolution = abtem_fft.CachedFFTWConvolution()

    convolution(array.copy(), kernel, True)
    assert len(count_fftw_plans) == 2

    with config.set(setting):
        convolution(array.copy(), kernel, True)
        assert len(count_fftw_plans) == 4, f"{setting} ignored by the plan cache"
        # ...and the plans built under it are themselves reused
        convolution(array.copy(), kernel, True)
        assert len(count_fftw_plans) == 4

    # leaving the block restores the original configuration's plans
    convolution(array.copy(), kernel, True)
    assert len(count_fftw_plans) == 6


@requires_pyfftw
def test_cached_fftw_convolution_is_picklable_before_first_use():
    # threading.local is not picklable, so storing the cache in one made every
    # instance unpicklable -- including one that has never built a plan.
    # FreeSpacePropagator's documented `propagator=` reuse argument invites
    # sending exactly such an unused instance to a dask.distributed worker.
    cloudpickle = pytest.importorskip("cloudpickle")

    convolution = abtem_fft.CachedFFTWConvolution()
    restored = cloudpickle.loads(cloudpickle.dumps(convolution))

    rng = np.random.default_rng(5)
    array, kernel = _random_convolution_inputs(rng)
    result = restored(array.copy(), kernel, True)
    assert np.allclose(result, _convolution_reference(array, kernel), atol=1e-6)


@requires_pyfftw
def test_cached_fftw_convolution_is_picklable_after_use():
    # A plan cache built in one process/thread is not valid in another, so a
    # restored instance must drop it and transparently rebuild rather than
    # shipping a stale cache across the pickle boundary.
    cloudpickle = pytest.importorskip("cloudpickle")

    rng = np.random.default_rng(6)
    array, kernel = _random_convolution_inputs(rng)
    convolution = abtem_fft.CachedFFTWConvolution()
    convolution(array.copy(), kernel, True)

    restored = cloudpickle.loads(cloudpickle.dumps(convolution))
    assert not hasattr(restored, "_local") or not hasattr(
        restored._local, "cached"
    )

    result = restored(array.copy(), kernel, True)
    assert np.allclose(result, _convolution_reference(array, kernel), atol=1e-6)


class TestFftCropInterpolateEmptyNewShape:
    """`fft_crop`/`fft_interpolate` sliced off the batch dimensions with
    `array.shape[: -len(new_shape)]` / `array.shape[-len(new_shape) :]`, the
    same -0 bug as abtem/array.py's base-less ArrayObject sites: for
    `new_shape == ()` (every dimension is a batch dimension, none are being
    resized), `-len(new_shape)` is `-0`, which collapses to the wrong end.

    `WavesDetector(gpts=())` asks for no resampling, the same as `gpts=None`;
    `test_wavesdetector_empty_gpts_matches_none` checks that end to end.
    """

    @staticmethod
    def _array():
        import numpy as np

        rng = np.random.default_rng(0)
        return (
            rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        ).astype(complex)

    def test_fft_crop_with_empty_new_shape_is_a_no_op(self):
        import numpy as np

        from abtem.core.fft import fft_crop

        array = self._array()
        assert np.array_equal(fft_crop(array, ()), array)

    def test_fft_interpolate_with_empty_new_shape_is_a_no_op(self):
        import numpy as np

        from abtem.core.fft import fft_interpolate

        array = self._array()
        out = fft_interpolate(array, ())
        assert out.shape == array.shape
        assert np.allclose(out, array)

    def test_wavesdetector_empty_gpts_matches_none(self):
        """`WavesDetector(gpts=())` gives the waves unchanged, the same as the
        documented `gpts=None` default."""
        import numpy as np

        import abtem
        from abtem.waves import Waves

        with abtem.config.set({"fft": "numpy"}):
            array = self._array().astype("complex64")
            waves = Waves(array, energy=100e3, extent=(10, 10))

            none_out = abtem.WavesDetector(gpts=None).detect(waves)
            empty_out = abtem.WavesDetector(gpts=()).detect(waves)

        assert np.array_equal(
            np.asarray(none_out.array), np.asarray(empty_out.array)
        )
        assert np.array_equal(np.asarray(empty_out.array), array)


_LAZY_CONVOLVE_CASES = [
    # the kernel spans the single block of x along every axis
    ((3, 16, 20), (3, 16, 20), (3, 16, 20)),
    ((3, 16, 20), (1, 16, 20), (16, 20)),
    ((3, 16, 20), (1, 16, 20), (1, 16, 20)),
    # the kernel spans several blocks of x
    ((3, 16, 20), (1, 16, 20), (3, 16, 20)),
    ((3, 16, 20), (2, 16, 20), (3, 1, 20)),
    ((2, 3, 16, 20), (1, 2, 16, 20), (3, 16, 20)),
    ((2, 3, 16, 20), (1, 3, 16, 20), (2, 1, 16, 20)),
    # x broadcasts against a longer kernel axis
    ((1, 16, 20), (1, 16, 20), (3, 16, 20)),
    # x is split along the grid
    ((3, 16, 20), (3, 8, 20), (16, 20)),
    ((3, 16, 20), (1, (10, 6), (5, 5, 10)), (3, 16, 20)),
]


def _random_complex(rng, shape, dtype=np.complex64):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("shape, chunks, kernel_shape", _LAZY_CONVOLVE_CASES)
def test_lazy_fft2_convolve_matches_eager(shape, chunks, kernel_shape, device):
    """A lazy `fft2_convolve` gives the eager result, values and shape, also when
    the kernel has an axis longer than a block of x. Each block of x used to be
    convolved with the whole kernel, so it took the kernel's length along that
    axis, and the computed array was longer than the declared one."""
    import dask.array as da

    from abtem.core.backend import asnumpy, copy_to_device
    from abtem.core.fft import fft2_convolve

    rng = np.random.default_rng(0)
    x = copy_to_device(_random_complex(rng, shape), device)
    kernel = copy_to_device(_random_complex(rng, kernel_shape), device)

    # On the CPU the NumPy FFT, so that the blocks and the whole array are
    # transformed alike whatever their alignment in memory, and the results are
    # compared exactly; a device FFT may differ in the last bits by batch size.
    with config.set({"fft": "numpy"}):
        expected = asnumpy(fft2_convolve(x.copy(), kernel))
        lazy = fft2_convolve(da.from_array(x, chunks=chunks), kernel)
        assert lazy.shape == expected.shape
        result = asnumpy(lazy.compute(scheduler="synchronous"))

    assert result.shape == expected.shape
    if device == "cpu":
        np.testing.assert_array_equal(result, expected)
    else:
        np.testing.assert_allclose(
            result, expected, rtol=0, atol=1e-5 * np.abs(expected).max()
        )


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("chunks", [(3, 8, 20), (3, 16, 7), (1, (10, 6), (5, 5, 10))])
@pytest.mark.parametrize("func_name", ["fft2", "ifft2", "fftn"])
def test_lazy_fft_of_an_array_split_along_the_transformed_axes(
    func_name, chunks, device
):
    """A lazy transform gives the eager result, and one chunk along every
    transformed axis, when its input is split along them."""
    import dask.array as da

    from abtem.core.backend import asnumpy, copy_to_device

    func = getattr(abtem_fft, func_name)
    rng = np.random.default_rng(0)
    x = copy_to_device(_random_complex(rng, (3, 16, 20)), device)

    with config.set({"fft": "numpy"}):
        expected = asnumpy(func(x.copy()))
        lazy = func(da.from_array(x, chunks=chunks))
        result = asnumpy(lazy.compute(scheduler="synchronous"))

    assert [len(c) for c in lazy.chunks[-2:]] == [1, 1]
    if device == "cpu":
        np.testing.assert_array_equal(result, expected)
    else:
        np.testing.assert_allclose(
            result, expected, rtol=0, atol=1e-5 * np.abs(expected).max()
        )


@pytest.mark.float64
@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("shape, chunks, kernel_shape", _LAZY_CONVOLVE_CASES)
def test_lazy_fft2_convolve_declares_the_dtype_it_computes(
    shape, chunks, kernel_shape, device
):
    """With a complex128 kernel and complex64 x, the product is taken in place,
    keeping complex64, unless x is the side that broadcasts; then it is promoted
    to complex128, as eagerly. The lazy result declares what its blocks give."""
    import dask.array as da

    from abtem.core.backend import copy_to_device
    from abtem.core.fft import fft2_convolve

    rng = np.random.default_rng(0)
    x = copy_to_device(_random_complex(rng, shape), device)
    kernel = copy_to_device(_random_complex(rng, kernel_shape, np.complex128), device)

    lazy = fft2_convolve(da.from_array(x, chunks=chunks), kernel)
    computed = lazy.compute(scheduler="synchronous")

    assert lazy.dtype == computed.dtype == fft2_convolve(x.copy(), kernel).dtype


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("kernel_shape", [(16, 20), (1, 16, 20), (3, 16, 20)])
def test_lazy_fft2_convolve_of_unknown_chunk_sizes(kernel_shape, device):
    """An x whose leading axis has unknown chunk sizes (NaN, as after filtering)
    is convolved block by block, with the kernel whole where its blocks cannot be
    matched to those of x."""
    import dask.array as da

    from abtem.core.backend import asnumpy, copy_to_device
    from abtem.core.fft import fft2_convolve

    rng = np.random.default_rng(0)
    array = _random_complex(rng, (3, 16, 20))
    kernel = _random_complex(rng, kernel_shape)
    if len(kernel_shape) == 3 and kernel_shape[0] == 3:
        # A kernel axis longer than 1 against the unknown axis must fit every
        # block, so x is in a single block along it.
        chunks = (3, 16, 20)
    else:
        chunks = (1, 16, 20)
    known = copy_to_device(da.from_array(array, chunks=chunks), device)
    x = da.Array(
        known.dask,
        known.name,
        chunks=((np.nan,) * len(known.chunks[0]),) + known.chunks[1:],
        meta=known._meta,
    )
    assert np.isnan(x.shape[0])
    kernel = copy_to_device(kernel, device)

    with config.set({"fft": "numpy"}):
        expected = asnumpy(fft2_convolve(copy_to_device(array, device), kernel))
        result = asnumpy(fft2_convolve(x, kernel).compute(scheduler="synchronous"))

    np.testing.assert_allclose(
        result, expected, rtol=0, atol=1e-5 * np.abs(expected).max()
    )


@pytest.mark.parametrize(
    "lengths, expected",
    [
        ((360, 360), (512, 512)),  # a power of two wins despite 2x the pixels
        ((480, 512), (512, 512)),
        ((1000, 1000), (1024, 1024)),
        ((300, 300), None),  # 512^2 would be 2.9x the pixels: not worth it
        ((600, 600), None),
        ((512, 512), None),
        ((272, 272), (280, 280)),  # 2^4 * 17 is off Metal's fast path entirely
    ],
)
def test_metal_fft_advice(lengths, expected):
    from abtem.core.fft import metal_fft_advice

    assert metal_fft_advice(lengths) == expected


@pytest.mark.parametrize(
    "lengths, slow",
    [
        ((360, 360), False),  # powers of two are no faster in double-float
        ((448, 448), True),  # 7 * 64
        ((490, 512), True),  # 7^2 * 10
        ((2100, 64), True),  # beyond one threadgroup
        ((2048, 2048), False),
    ],
)
def test_emulated_fft_advice(lengths, slow):
    from abtem.core.fft import emulated_fft_advice

    assert (emulated_fft_advice(lengths) is not None) == slow


def test_emulated_fft_advice_suggests_lengths_without_a_seven():
    from abtem.core.fft import emulated_fft_advice

    assert "450 x 512" in emulated_fft_advice((448, 512))


def test_metal_and_emulated_warnings_warn_once_per_grid():
    from abtem.core.fft import (
        SlowFFTSizeWarning,
        _warn_slow_metal_fft_size,
        warn_if_slow_emulated_fft,
    )

    _warned_slow_fft_shapes.clear()
    with pytest.warns(SlowFFTSizeWarning, match="512 x 512"):
        _warn_slow_metal_fft_size((4, 360, 360))
    with pytest.warns(SlowFFTSizeWarning, match="factor 7"):
        warn_if_slow_emulated_fft((448, 448))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_slow_metal_fft_size((4, 360, 360))
        warn_if_slow_emulated_fft((448, 448))
        # Good grids, and grids too small to matter, never warn.
        _warn_slow_metal_fft_size((4, 512, 512))
        _warn_slow_metal_fft_size((4, 200, 200))
        warn_if_slow_emulated_fft((360, 360))
        warn_if_slow_emulated_fft((7, 7))


@pytest.mark.parametrize("value", ["numpy", "NumPy", "fftw", "FFTW"])
def test_the_fft_configuration_names_a_library_in_any_case(value):
    """Device-independent: the configuration 'fft' chooses the CPU library."""
    from abtem.core import config
    from abtem.core.fft import fft2

    x = np.random.default_rng(0).standard_normal((2, 8, 12)).astype(np.complex64)
    with config.set({"fft": value}), warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = np.fft.fft2(x)
        scale = np.abs(expected).max()
        np.testing.assert_allclose(fft2(x), expected, rtol=0, atol=1e-5 * scale)


@pytest.mark.parametrize("value", [None, 1, "", "fftw3", np.array([1, 0])], ids=repr)
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_an_invalid_fft_configuration_uses_fftw_with_a_warning(value, lazy):
    """Device-independent: the configuration 'fft' chooses the CPU library. It is
    read in every FFT, so an invalid value must not end a computation."""
    import dask.array as da

    from abtem.core import config
    from abtem.core.fft import fft2

    x = np.random.default_rng(0).standard_normal((2, 8, 12)).astype(np.complex64)
    _warned_slow_fft_shapes.clear()
    with config.set({"fft": value}):
        with pytest.warns(UserWarning, match="configuration 'fft'") as record:
            if lazy:
                result = fft2(da.from_array(x, chunks=(1, -1, -1)))
                result = result.compute(scheduler="synchronous")
            else:
                result = fft2(x)
    assert repr(value) in str(record[0].message)
    expected = np.fft.fft2(x)
    scale = np.abs(expected).max()
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-5 * scale)


def test_an_invalid_fft_configuration_warns_once_per_value():
    """Device-independent: the configuration 'fft' is read in each FFT of a NumPy
    array, so the warning must not repeat with each one."""
    from abtem.core import config
    from abtem.core.fft import fft2

    x = np.random.default_rng(0).standard_normal((2, 8, 12)).astype(np.complex64)
    _warned_slow_fft_shapes.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for value in ["fftw3", "fftw3", "fftw4", [1], [1]]:
            with config.set({"fft": value}):
                fft2(x)
                fft2(x)
    named = [str(w.message) for w in caught if "configuration 'fft'" in str(w.message)]
    assert len(named) == 3
    assert [repr(v) in m for v, m in zip(["fftw3", "fftw4", [1]], named)] == [True] * 3
