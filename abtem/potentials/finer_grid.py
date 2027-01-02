"""Transmission functions of a potential on a finer grid than that of the waves.

The multislice multiplies the waves by ``exp(i sigma V)``, limited to the frequencies
inside the antialiasing aperture. Near a heavy nucleus ``sigma V`` is several radians,
and frequencies of the potential beyond the Nyquist frequency of the waves' grid then
change the transmission function inside the aperture. So the potential is evaluated on a
finer grid, and only the transmission function is brought to the grid of the waves.

The fine arrays are not stored: the potential is transformed to real space a block of
rows at a time, and of its transmission function only the frequencies inside the
aperture are kept.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Optional

import numpy as np
import scipy.fft
from numba import jit  # type: ignore

from abtem.antialias import antialias_aperture
from abtem.core import config
from abtem.core.backend import asnumpy, cp, get_array_module
from abtem.core.complex import complex_exponential_scaled
from abtem.core.fft import (
    _configure_cufft_cache,
    _cupy_fft_with_cache_fallback,
    is_fast_fft_size,
)
from abtem.core.utils import get_dtype

# The potential is exact up to this fraction of the Nyquist frequency of the finer grid,
# and tapered to zero there. The fine potential is not returned to anyone, so the taper
# can start late: the ringing it leaves is far beyond the aperture.
TAPER_START = 0.95
# Rows of the fine grid transformed at once on the host, to stay in the cache
_HOST_BLOCK = 32


def transmission_oversampling() -> float:
    """The configured ratio of the finer grid to that of the waves, 1 for none."""
    value = config.get("potential.transmission-oversampling")
    try:
        oversampling = float(value)
    except (TypeError, ValueError):
        oversampling = math.nan
    if not (math.isfinite(oversampling) and oversampling >= 1.0):
        raise ValueError(
            "the configuration option 'potential.transmission-oversampling' must be a "
            f"number of at least 1, got {value!r}"
        )
    return oversampling


def finer_gpts(gpts: tuple[int, int], oversampling: float) -> tuple[int, int]:
    """The smallest even and fast FFT sizes of at least `oversampling` times `gpts`."""

    def size(n: int) -> int:
        n = math.ceil(n * oversampling - 1e-6)
        n += n % 2
        while not is_fast_fft_size(n):
            n += 2
        return n

    return size(gpts[0]), size(gpts[1])


@jit(nopython=True, nogil=True, cache=True)
def _weighted_bits(bits) -> int:
    total = np.uint64(0)
    weight = np.uint64(1)
    for i in range(bits.shape[0]):
        total += np.uint64(bits[i]) * weight
        weight += np.uint64(2)
    return total


def array_checksum(array) -> int:
    """A number that changes when any value of `array` does, or when two of different
    value change places: a sum of the bits of the values, weighted by their position in
    their image (the last two axes), in whole numbers, so that it has no rounding."""
    xp = get_array_module(array)
    on_cuda = cp is not None and xp is cp
    total = 0
    for index in np.ndindex(array.shape[:-2]):
        image = array[index].reshape(-1)
        if not on_cuda:
            image = np.ascontiguousarray(asnumpy(image))
        bits = image.view(f"u{min(image.dtype.itemsize, 8)}")
        if on_cuda:
            weights = 2 * xp.arange(bits.size, dtype=np.uint64) + 1
            image_total = int((bits.astype(np.uint64) * weights).sum())
        else:
            image_total = int(_weighted_bits(bits))
        total = (31 * total + image_total) % 2**64
    return total


def taper(k, start: float, xp=np):
    """One up to `start`, falling as a raised cosine to zero at ``k = 1``."""
    if start >= 1.0:
        return xp.where(k < 1.0, 1.0, 0.0)
    phase = (k - start) / (1.0 - start)
    phase = xp.where(phase > 0.0, phase, 0.0)
    phase = xp.where(phase < 1.0, phase, 1.0)
    return 0.5 * (1.0 + xp.cos(np.pi * phase))


def fft_threads() -> int:
    """Threads of a host FFT, as configured for the FFT library in use."""
    library = config.get("fft")
    if library not in ("fftw", "mkl"):
        return 1
    return max(int(config.get(f"{library}.threads") or 1), 1)


def host_rfft2(x: np.ndarray) -> np.ndarray:
    return scipy.fft.rfft2(x, workers=fft_threads())


def host_irfft2(x: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return scipy.fft.irfft2(x, s=tuple(shape), workers=fft_threads())


@jit(nopython=True, nogil=True, cache=True)
def _complex_exponential_float32(x, scale, out):
    """``exp(i scale x)`` into `out`, the real and imaginary parts interleaved. The
    polynomials are those of Cephes' sinf and cosf, in a form the compiler
    vectorizes; the error is below 1e-7 for the phases of a potential."""
    a = np.float32(1.5703125)
    b = np.float32(4.837512969970703125e-4)
    c = np.float32(7.54978995489188216e-8)
    half = np.float32(0.5)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            phase = x[i, j] * scale
            turns = np.floor(phase * np.float32(0.6366197723675814) + half)
            quadrant = np.int32(turns)
            r = ((phase - turns * a) - turns * b) - turns * c
            z = r * r
            sine = (
                (np.float32(-1.9515295891e-4) * z + np.float32(8.3321608736e-3)) * z
                - np.float32(1.6666654611e-1)
            ) * z * r + r
            cosine = (
                (
                    (
                        np.float32(2.443315711809948e-5) * z
                        - np.float32(1.388731625493765e-3)
                    )
                    * z
                    + np.float32(4.166664568298827e-2)
                )
                * z
                * z
                - half * z
                + np.float32(1.0)
            )
            swap = quadrant & 1
            real = sine if swap else cosine
            imag = cosine if swap else sine
            out[i, 2 * j] = -real if (quadrant + 1) & 2 else real
            out[i, 2 * j + 1] = -imag if quadrant & 2 else imag


@jit(nopython=True, nogil=True, cache=True)
def _complex_exponential_float64(x, scale, out):
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            phase = x[i, j] * scale
            out[i, 2 * j] = math.cos(phase)
            out[i, 2 * j + 1] = math.sin(phase)


@lru_cache(maxsize=4)
def _thread_pool(threads: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(threads, thread_name_prefix="abtem-transmission")


class FinerGridTransmission:
    """Makes transmission functions on the grid `gpts` of the waves, limited to the
    antialiasing aperture, from a potential on the grid `finer`."""

    def __init__(self, gpts, sampling, finer, xp):
        self._xp = xp
        self._gpts = tuple(gpts)
        self._finer = tuple(finer)
        window = antialias_aperture(self._gpts, sampling, xp=np)

        # the frequencies inside the aperture, from negative to positive
        self._negative = []
        index, finer_index = [], []
        for axis, (n, m) in enumerate(zip(self._gpts, self._finer)):
            profile = window[:, 0] if axis == 0 else window[0]
            reach = int(np.nonzero(profile[: n // 2 + 1])[0].max())
            j = np.arange(-reach, reach + 1)
            self._negative.append(int((j < 0).sum()))
            index.append(j % n)
            finer_index.append(j % m)

        scale = np.prod(self._gpts) / np.prod(self._finer)
        self._aperture = xp.asarray(
            window[np.ix_(*index)] * scale, dtype=get_dtype(complex=False)
        )
        self._index = tuple(xp.asarray(i) for i in index)
        self._finer_index = tuple(xp.asarray(i) for i in finer_index)

    def __call__(self, spectrum, field, sigma: float):
        """The transmission function on the grid of the waves, see `frequencies`."""
        return self.from_frequencies(self.frequencies(spectrum, field, sigma))

    def frequencies(self, spectrum, field, sigma: float):
        """The frequencies inside the aperture of the transmission function of the
        potential with the half spectrum `spectrum` (the layout of ``rfft2``) plus the
        real-space `field` on the finer grid. Either may be None, and with both None
        so is the result, for a transmission function of one. `spectrum` is
        overwritten."""
        if spectrum is None and field is None:
            return None
        if self._xp is np:
            return self._frequencies_on_host(spectrum, field, sigma)
        return self._frequencies_on_device(spectrum, field, sigma)

    def from_frequencies(self, kept):
        """The transmission function with the given `frequencies`, which are kept."""
        xp = self._xp
        complex_dtype = get_dtype(complex=True)
        if kept is None:
            return xp.ones(self._gpts, dtype=complex_dtype)
        if xp is not np:
            array = xp.zeros(self._gpts, dtype=complex_dtype)
            array[self._index[0][:, None], self._index[1][None]] = kept
            return self._fft("ifft2", array).astype(complex_dtype)

        threads = fft_threads()
        half = np.zeros((self._gpts[0], kept.shape[1]), dtype=complex_dtype)
        half[self._index[0]] = kept
        half = scipy.fft.ifft(half, axis=0, workers=threads, overwrite_x=True)
        array = np.zeros(self._gpts, dtype=complex_dtype)
        negative = self._negative[1]
        array[:, self._gpts[1] - negative :] = half[:, :negative]
        array[:, : half.shape[1] - negative] = half[:, negative:]
        return scipy.fft.ifft(array, axis=1, workers=threads, overwrite_x=True)

    def _frequencies_on_host(self, spectrum, field, sigma):
        fft = scipy.fft
        threads = fft_threads()
        complex_dtype, real_dtype = get_dtype(complex=True), get_dtype(complex=False)
        exponential = (
            _complex_exponential_float32
            if real_dtype == np.float32
            else _complex_exponential_float64
        )
        rows, columns = self._finer
        if spectrum is not None:
            spectrum = fft.ifft(spectrum, axis=0, workers=threads, overwrite_x=True)
        kept = np.empty((rows, len(self._finer_index[1])), dtype=complex_dtype)
        negative = self._negative[1]

        def transmit(start):
            block = slice(start, start + _HOST_BLOCK)
            if spectrum is None:
                potential = field[block]
            else:
                potential = fft.irfft(spectrum[block], n=columns, axis=1)
                if field is not None:
                    potential += field[block]
            transmission = np.empty(potential.shape, dtype=complex_dtype)
            exponential(potential, real_dtype(sigma), transmission.view(real_dtype))
            transmission = fft.fft(transmission, axis=1, overwrite_x=True)
            # the frequencies from negative to positive, in two contiguous pieces
            kept[block, :negative] = transmission[:, columns - negative :]
            kept[block, negative:] = transmission[:, : kept.shape[1] - negative]

        starts = range(0, rows, _HOST_BLOCK)
        list((_thread_pool(threads).map if threads > 1 else map)(transmit, starts))

        kept = fft.fft(kept, axis=0, workers=threads, overwrite_x=True)
        return kept[self._finer_index[0]] * self._aperture

    def _fft(self, name, x, **kwargs):
        func = getattr(self._xp.fft, name)
        if self._xp is cp:
            _configure_cufft_cache()
            return _cupy_fft_with_cache_fallback(func, x, **kwargs)
        return func(x, **kwargs)

    def _frequencies_on_device(self, spectrum, field, sigma):
        xp = self._xp
        rows, columns = self._finer
        complex_dtype = get_dtype(complex=True)
        if spectrum is not None:
            spectrum = self._fft("ifft", spectrum, axis=0)
        kept = xp.empty((rows, len(self._finer_index[1])), dtype=complex_dtype)

        # in quarters, which bounds the memory of the fine arrays
        step = max(-(-rows // 4), 256)
        for start in range(0, rows, step):
            block = slice(start, min(start + step, rows))
            if spectrum is None:
                potential = field[block]
            else:
                potential = self._fft("irfft", spectrum[block], n=columns, axis=1)
                if field is not None:
                    potential += field[block]
            transmission = complex_exponential_scaled(potential, sigma)
            del potential
            transmission = self._fft("fft", transmission, axis=1)
            kept[block] = transmission[:, self._finer_index[1]]
            del transmission
        del spectrum

        return self._fft("fft", kept, axis=0)[self._finer_index[0]] * self._aperture


@lru_cache(maxsize=8)
def _cached_transmission(gpts, sampling, finer, device, *_):
    return FinerGridTransmission(gpts, sampling, finer, get_array_module(device))


def finer_grid_transmission(gpts, sampling, finer, device) -> FinerGridTransmission:
    """The `FinerGridTransmission` of the grids, on the current device."""
    from abtem.integrals import _device_cache_key

    device_key = _device_cache_key(device)
    if isinstance(device_key, tuple):
        name, number = device_key
    else:
        name, number = device_key, 0
    return _cached_transmission(
        tuple(gpts),
        tuple(float(d) for d in sampling),
        tuple(finer),
        name,
        number,
        str(np.dtype(get_dtype(complex=False))),
        float(config.get("antialias.cutoff")),
        float(config.get("antialias.taper")),
    )


def pad_half_spectrum(spectrum, gpts, finer, xp) -> Optional[np.ndarray]:
    """The half spectrum on the grid `finer` of a real field with the half spectrum
    `spectrum` on the grid `gpts`, with the same values at the points they share. The
    field must hold nothing at its Nyquist frequency."""
    n, m = gpts
    half = (m - 1) // 2 + 1
    positive, negative = (n - 1) // 2 + 1, (n - 1) // 2
    padded = xp.zeros((finer[0], finer[1] // 2 + 1), dtype=spectrum.dtype)
    scale = float(np.prod(finer) / np.prod(gpts))
    padded[:positive, :half] = spectrum[:positive, :half] * scale
    if negative:
        padded[-negative:, :half] = spectrum[-negative:, :half] * scale
    return padded
