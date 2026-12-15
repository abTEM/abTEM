from __future__ import annotations

import math
from functools import lru_cache
from typing import Callable

import numba  # type: ignore
import numpy as np
from numba import njit, prange

from abtem.core.backend import check_cupy_is_installed, cp, get_array_module

# 1D first-derivative centered stencils
first_derivative_fd_coefficients = {
    2: [-0.5, 0.0, 0.5],
    4: [1 / 12, -2 / 3, 0.0, 2 / 3, -1 / 12],
    6: [-1 / 60, 3 / 20, -3 / 4, 0.0, 3 / 4, -3 / 20, 1 / 60],
    8: [
        1 / 280,
        -4 / 105,
        1 / 5,
        -4 / 5,
        0.0,
        4 / 5,
        -1 / 5,
        4 / 105,
        -1 / 280,
    ],
}


_THREADS = 256

_PAULI_KERNELS = r"""
#include <cupy/complex.cuh>

#define THREADS 256

// One thread per element of the (batch, x, y) wave array; the thread index is
// split into (m, i, j) with y fastest, so neighbouring threads read neighbouring
// columns. Neighbours across the boundary are found by wrapping the index.
//
// Template parameters: T the complex floating-point type, R its real type.

// Sum of v over the block, written to partial[blockIdx.x] by thread 0. Every
// thread of the block must call it (a thread past the end passes 0). The
// partial sums are added on the host side in a fixed order, so the total does
// not change from run to run, as a sum with atomics would.
template<typename R>
__device__ __forceinline__ void block_sum(R v, R* __restrict__ partial) {
    __shared__ R shared[THREADS];
    shared[threadIdx.x] = v;
    __syncthreads();
    for (int stride = THREADS / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = shared[0];
}

template<typename T, typename R>
__device__ __forceinline__ R abs_of(const T z) {
    return sqrt(z.real() * z.real() + z.imag() * z.imag());
}

// A_x d/dx + A_y d/dy of the waves at (m, i, j), for the fields ax, ay there:
// ax * (sum_k cx[k] a[i + k, j]) + ay * (sum_k cy[k] a[i, j + k]). The
// coefficients are real, so each tap is two real multiplications, and the
// complex fields multiply the two sums once instead of every tap.
template<typename T, typename R>
__device__ __forceinline__ T a_dot_grad_point(
    const T* __restrict__ a, const R* __restrict__ cx, const R* __restrict__ cy,
    const int n, const int H, const int W,
    const int m, const int i, const int j, const T ax, const T ay
) {
    const T* am = a + (long long)m * H * W;
    R sx_re = 0, sx_im = 0, sy_re = 0, sy_im = 0;
    for (int k = -n; k <= n; k++) {
        int ik = i + k;
        if (ik < 0) ik += H; else if (ik >= H) ik -= H;
        int jk = j + k;
        if (jk < 0) jk += W; else if (jk >= W) jk -= W;
        const T vx = am[(long long)ik * W + j];
        const T vy = am[(long long)i * W + jk];
        const R ckx = cx[k + n];
        const R cky = cy[k + n];
        sx_re += ckx * vx.real();
        sx_im += ckx * vx.imag();
        sy_re += cky * vy.real();
        sy_im += cky * vy.imag();
    }
    return ax * T(sx_re, sx_im) + ay * T(sy_re, sy_im);
}

// out = scale * (A_x d/dx + A_y d/dy) a, and optionally accumulator += out;
// partial[block] is the sum of |out| over the block.
// Ax, Ay: (H, W); Ax_u: (Bu, W); Ay_u: (Bu, H), indexed by m % Bu.
template<typename T, typename R>
__device__ __forceinline__ void series_term_impl(
    T* __restrict__ out, const T* __restrict__ a,
    const T* __restrict__ Ax, const T* __restrict__ Ay,
    const T* __restrict__ Ax_u, const T* __restrict__ Ay_u,
    const R* __restrict__ cx, const R* __restrict__ cy,
    const T* __restrict__ scale, T* __restrict__ accumulator,
    R* __restrict__ partial,
    const int accumulate, const int n, const int M, const int H, const int W,
    const int Bu
) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    R amplitude = 0;
    if (idx < (long long)M * H * W) {
        const int j = (int)(idx % W);
        const long long r = idx / W;
        const int i = (int)(r % H);
        const int m = (int)(r / H);
        const int bu = m % Bu;

        const T ax = Ax[(long long)i * W + j] + Ax_u[(long long)bu * W + j];
        const T ay = Ay[(long long)i * W + j] + Ay_u[(long long)bu * H + i];
        const T value = scale[0]
            * a_dot_grad_point<T, R>(a, cx, cy, n, H, W, m, i, j, ax, ay);
        out[idx] = value;
        if (accumulate) accumulator[idx] += value;
        amplitude = abs_of<T, R>(value);
    }
    block_sum<R>(amplitude, partial);
}

// In place, for waves a of shape (P, 2, Q, H, W) with the spin axis second:
// [up, down] <- t * [[u, ud], [du, conj(u)]] [up, down], pixel by pixel;
// partial[block] is the sum of |up| + |down| of the result over the block.
template<typename T, typename R>
__device__ __forceinline__ void spin_rotation_impl(
    T* __restrict__ a, const T* __restrict__ t, const T* __restrict__ u,
    const T* __restrict__ ud, const T* __restrict__ du, R* __restrict__ partial,
    const int P, const int Q, const int H, const int W
) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    R amplitude = 0;
    if (idx < (long long)P * Q * H * W) {
        const long long HW = (long long)H * W;
        const int ij = (int)(idx % HW);
        const long long r = idx / HW;
        const int q = (int)(r % Q);
        const int p = (int)(r / Q);

        const long long up_at = (((long long)p * 2 + 0) * Q + q) * HW + ij;
        const long long down_at = (((long long)p * 2 + 1) * Q + q) * HW + ij;
        const T up = a[up_at];
        const T down = a[down_at];
        const T uu = u[ij];
        const T conj_u = T(uu.real(), -uu.imag());
        const T new_up = (uu * up + ud[ij] * down) * t[ij];
        const T new_down = (conj_u * down + du[ij] * up) * t[ij];
        a[up_at] = new_up;
        a[down_at] = new_down;
        amplitude = abs_of<T, R>(new_up) + abs_of<T, R>(new_down);
    }
    block_sum<R>(amplitude, partial);
}

#define PAULI_KERNELS(NAME, T, R) \
extern "C" __global__ void series_term_##NAME( \
    T* out, const T* a, const T* Ax, const T* Ay, const T* Ax_u, const T* Ay_u, \
    const R* cx, const R* cy, const T* scale, T* accumulator, R* partial, \
    int accumulate, int n, int M, int H, int W, int Bu \
) { \
    series_term_impl<T, R>(out, a, Ax, Ay, Ax_u, Ay_u, cx, cy, scale, accumulator, \
                           partial, accumulate, n, M, H, W, Bu); \
} \
extern "C" __global__ void spin_rotation_##NAME( \
    T* a, const T* t, const T* u, const T* ud, const T* du, R* partial, \
    int P, int Q, int H, int W \
) { \
    spin_rotation_impl<T, R>(a, t, u, ud, du, partial, P, Q, H, W); \
}

PAULI_KERNELS(c64, complex<float>, float)
PAULI_KERNELS(c128, complex<double>, double)
"""


@lru_cache(maxsize=None)
def _pauli_kernels(name: str) -> tuple[Callable, Callable]:
    """The compiled (series term, spin rotation) kernels for the complex type
    `name`, "c64" or "c128". Compiled once and cached by CuPy."""
    check_cupy_is_installed()
    # no --std option: the dialect requirement comes from CuPy's bundled headers
    # (see `abtem.finite_difference._init_laplace_stencil_kernels`)
    module = cp.RawModule(code=_PAULI_KERNELS)
    return (
        module.get_function(f"series_term_{name}"),
        module.get_function(f"spin_rotation_{name}"),
    )


def _kernel_name(dtype) -> str:
    if dtype == np.complex64:
        return "c64"
    if dtype == np.complex128:
        return "c128"
    raise TypeError(f"the GPU kernels need complex64 or complex128, got {dtype}")


def _blocks(total: int) -> int:
    """The number of blocks of `_THREADS` threads that cover `total` elements."""
    return math.ceil(total / _THREADS)


@lru_cache(maxsize=None)
def _a_dot_gradient_stencil(
    accuracy: int,
    sampling: tuple[float, float],
    dtype=np.complex64,
    device: str = "cpu",
) -> Callable:
    """
    Build (and cache) a fused stencil function computing
    A_x * d/dx + A_y * d/dy of a wave-function array with periodic (wrap)
    boundaries.

    The returned function takes (waves, A_x, A_y, A_x_uniform, A_y_uniform)
    where waves has shape (..., nx, ny) -- axis -2 is x and axis -1 is y,
    following the abTEM array convention -- and A_x, A_y have shape (nx, ny).
    Neighbours across the boundary are found by wrapping the index, so
    neither the waves nor the fields are padded. Its `series_term` attribute
    computes one Taylor-series term of exp(scale * A.grad), adds it to an
    accumulator and sums its absolute values in the same pass.

    Cached on (accuracy, sampling, dtype, device): a fresh `@njit` closure
    forces numba to recompile from scratch even when functionally identical
    to one already compiled, and `ADotGradientOperator` is instantiated
    anew inside every `pauli_multislice_and_detect` call -- once per lazy
    dask chunk on the scanned path -- so without this cache, every chunk
    would pay a full JIT compile (order of a second) independently.
    """
    if accuracy not in first_derivative_fd_coefficients:
        raise ValueError(
            f"derivative_accuracy must be one of "
            f"{sorted(first_derivative_fd_coefficients)}, got {accuracy}"
        )

    c = np.array(first_derivative_fd_coefficients[accuracy])
    # the coefficients are real: the taps multiply the waves by them, and the
    # complex fields multiply the sums of the taps
    real_dtype = np.zeros(1, dtype=dtype).real.dtype
    cx = (c / sampling[0]).astype(real_dtype)
    cy = (c / sampling[1]).astype(real_dtype)
    cx = np.roll(cx, -(len(cx) // 2))
    cy = np.roll(cy, -(len(cy) // 2))
    n = len(c) // 2

    # `Ax_u` / `Ay_u` carry a per-ensemble-member *uniform* contribution to
    # A_x / A_y, used by the probe-centred gauge (see `pauli_multislice`'s
    # `gauge_origin`). For an axial B_avg the uniform vector potential
    # A_np = 1/2 B_avg x (r - r0) is separable: A_x depends only on y (and on
    # the member's own gauge origin) and A_y only on x, so a per-member
    # (B, W) / (B, H) pair replaces what would otherwise be a full (B, H, W)
    # field per member -- hundreds of MB at production grid sizes. The
    # leading axis is indexed modulo its length, so passing length-1 zeros
    # disables the term with no branching in the inner loop.

    @njit(inline="always", fastmath=True)
    def _point_cpu(a, m, i, j, ax, ay):
        _, H, W = a.shape
        sum_x = dtype(0.0)
        sum_y = dtype(0.0)
        for k in range(-n, n + 1):
            ik = i + k
            if ik < 0:
                ik += H
            elif ik >= H:
                ik -= H
            jk = j + k
            if jk < 0:
                jk += W
            elif jk >= W:
                jk -= W
            sum_x += cx[k] * a[m, ik, j]
            sum_y += cy[k] * a[m, i, jk]
        return ax * sum_x + ay * sum_y

    # One pass over the rows of every member: rows rather than members are
    # the parallel unit, so a single probe position still uses every core.
    @njit(parallel=True, fastmath=True)
    def _stencil_cpu(a, Ax, Ay, Ax_u, Ay_u, out):
        M, H, W = a.shape
        Bu = Ax_u.shape[0]
        for r in prange(M * H):
            m = r // H
            i = r % H
            bu = m % Bu
            for j in range(W):
                ax = Ax[i, j] + Ax_u[bu, j]
                ay = Ay[i, j] + Ay_u[bu, i]
                out[m, i, j] = _point_cpu(a, m, i, j, ax, ay)

    @njit(parallel=True, fastmath=True)
    def _series_term_cpu(
        a, Ax, Ay, Ax_u, Ay_u, scale, out, accumulator, accumulate, row_amplitude
    ):
        M, H, W = a.shape
        Bu = Ax_u.shape[0]
        for r in prange(M * H):
            m = r // H
            i = r % H
            bu = m % Bu
            amplitude = 0.0
            for j in range(W):
                ax = Ax[i, j] + Ax_u[bu, j]
                ay = Ay[i, j] + Ay_u[bu, i]
                value = scale * _point_cpu(a, m, i, j, ax, ay)
                out[m, i, j] = value
                if accumulate:
                    accumulator[m, i, j] += value
                amplitude += abs(value)
            row_amplitude[r] = amplitude

    # The coefficients of the GPU kernels, in natural order (index k + n for
    # offset k) and on the device. Made here, not when the first term is
    # computed: this stencil is cached and shared by the threads of a lazy
    # computation, and a coefficient made on first use by one thread could be
    # missed by another.
    gpu_coefficients = {}
    if device == "gpu":
        check_cupy_is_installed()
        gpu_coefficients["x"] = cp.asarray(np.roll(cx, n))
        gpu_coefficients["y"] = cp.asarray(np.roll(cy, n))

    def _gpu_launch(a, Ax, Ay, Ax_uniform, Ay_uniform, scale, out, accumulator,
                    accumulate, need_amplitude):
        """Compute one term on the device; return the sum of its absolute values
        (0.0 when `need_amplitude` is false)."""
        series_term_kernel, _ = _pauli_kernels(_kernel_name(a.dtype))
        M, H, W = a.shape
        blocks = _blocks(M * H * W)
        partial = cp.empty(blocks, dtype=real_dtype)
        series_term_kernel(
            (blocks,), (_THREADS,),
            (
                out, a, cp.ascontiguousarray(Ax), cp.ascontiguousarray(Ay),
                cp.ascontiguousarray(Ax_uniform), cp.ascontiguousarray(Ay_uniform),
                gpu_coefficients["x"], gpu_coefficients["y"],
                cp.asarray([scale], dtype=dtype), accumulator, partial,
                np.int32(accumulate), np.int32(n), np.int32(M), np.int32(H),
                np.int32(W), np.int32(Ax_uniform.shape[0]),
            ),
        )
        return float(partial.sum()) if need_amplitude else 0.0

    def zero_uniform(xp, n_points):
        """A disabled uniform term: one row of zeros, broadcast by the
        modulo indexing in the kernels."""
        return xp.zeros((1, n_points), dtype=dtype)

    def _prepare(a, Ax_uniform, Ay_uniform):
        if a.shape[-2] <= n or a.shape[-1] <= n:
            raise ValueError(
                f"the grid {a.shape[-2:]} is too small for a derivative stencil "
                f"reaching {n} points"
            )
        xp = get_array_module(a)
        a = xp.ascontiguousarray(a.reshape(-1, *a.shape[-2:]))
        if Ax_uniform is None:
            Ax_uniform = zero_uniform(xp, a.shape[2])
        if Ay_uniform is None:
            Ay_uniform = zero_uniform(xp, a.shape[1])
        return xp, a, Ax_uniform, Ay_uniform

    def _stencil(a, Ax, Ay, Ax_uniform=None, Ay_uniform=None):
        original_shape = a.shape
        xp, a, Ax_uniform, Ay_uniform = _prepare(a, Ax_uniform, Ay_uniform)
        out = xp.empty_like(a)

        if device == "cpu":
            _stencil_cpu(a, Ax, Ay, Ax_uniform, Ay_uniform, out)
        elif device == "gpu":
            _gpu_launch(
                a, Ax, Ay, Ax_uniform, Ay_uniform, 1.0, out, out, False, False
            )
        else:
            raise ValueError(f"Unsupported device: {device}")

        return out.reshape(original_shape)

    def series_term(
        a, Ax, Ay, Ax_uniform, Ay_uniform, scale, accumulator=None, out=None
    ):
        """
        One Taylor-series term, `scale * (A_x d/dx + A_y d/dy) a`, and the sum
        of its absolute values. When `accumulator` is given (a C-contiguous
        array of the shape of `a`, not `a` itself), the term is also added to
        it in the same pass. `out` may be passed to reuse a buffer of the
        shape of `a`.
        """
        original_shape = a.shape
        xp, a, Ax_uniform, Ay_uniform = _prepare(a, Ax_uniform, Ay_uniform)
        if out is None:
            out = xp.empty_like(a)
        out = out.reshape(a.shape)

        accumulate = accumulator is not None
        if accumulate:
            if not accumulator.flags.c_contiguous:
                raise ValueError("the accumulator must be C-contiguous")
            accumulator = accumulator.reshape(a.shape)
        else:
            accumulator = out

        scale = dtype(scale)
        if device == "cpu":
            row_amplitude = np.empty(a.shape[0] * a.shape[1], dtype=a.real.dtype)
            _series_term_cpu(
                a, Ax, Ay, Ax_uniform, Ay_uniform, scale, out, accumulator,
                accumulate, row_amplitude,
            )
            amplitude = row_amplitude.sum()
        elif device == "gpu":
            amplitude = _gpu_launch(
                a, Ax, Ay, Ax_uniform, Ay_uniform, scale, out, accumulator,
                accumulate, True,
            )
        else:
            raise ValueError(f"Unsupported device: {device}")

        return out.reshape(original_shape), float(amplitude)

    _stencil.series_term = series_term
    _stencil.zero_uniform = zero_uniform
    # sum |c_k| per direction: the L1 norm of A.grad is at most
    # max|A_x| * sum|c_x| + max|A_y| * sum|c_y| (each value of the waves
    # enters 2n + 1 outputs, weighted by |c_k|).
    _stencil.coefficient_sums = (float(np.abs(cx).sum()), float(np.abs(cy).sum()))

    return _stencil


@njit(parallel=True)
def _spin_rotation_cpu(a, t, u, u_up_down, u_down_up, row_amplitude):
    P, _, Q, H, W = a.shape
    for r in prange(P * Q * H):
        p = r // (Q * H)
        q = (r // H) % Q
        i = r % H
        amplitude = 0.0
        for j in range(W):
            up = a[p, 0, q, i, j]
            down = a[p, 1, q, i, j]
            new_up = (u[i, j] * up + u_up_down[i, j] * down) * t[i, j]
            new_down = (u[i, j].conjugate() * down + u_down_up[i, j] * up) * t[i, j]
            a[p, 0, q, i, j] = new_up
            a[p, 1, q, i, j] = new_down
            amplitude += abs(new_up) + abs(new_down)
        row_amplitude[r] = amplitude


def spin_rotation(array, spin_axis, t, u, u_up_down, u_down_up):
    """
    Apply, in place and in one pass, the per-pixel spin rotation
    [[u, u_up_down], [u_down_up, conj(u)]] followed by the scalar
    transmission `t` to spinor waves whose spin axis is `spin_axis`, and
    return the sum of the absolute values of the result. The per-pixel
    factors have the shape of the last two axes; `array` must be
    C-contiguous.
    """
    if not array.flags.c_contiguous:
        raise ValueError("the spinor array must be C-contiguous")
    shape = array.shape
    P = math.prod(shape[:spin_axis])
    Q = math.prod(shape[spin_axis + 1 : -2])
    view = array.reshape((P, 2, Q) + shape[-2:])
    xp = get_array_module(array)
    if xp is np:
        row_amplitude = np.empty(P * Q * shape[-2], dtype=array.real.dtype)
        _spin_rotation_cpu(view, t, u, u_up_down, u_down_up, row_amplitude)
        return float(row_amplitude.sum())
    _, spin_rotation_kernel = _pauli_kernels(_kernel_name(array.dtype))
    blocks = _blocks(P * Q * shape[-2] * shape[-1])
    partial = xp.empty(blocks, dtype=array.real.dtype)
    spin_rotation_kernel(
        (blocks,), (_THREADS,),
        (
            view, xp.ascontiguousarray(t), xp.ascontiguousarray(u),
            xp.ascontiguousarray(u_up_down), xp.ascontiguousarray(u_down_up),
            partial, np.int32(P), np.int32(Q), np.int32(shape[-2]),
            np.int32(shape[-1]),
        ),
    )
    return float(partial.sum())


@njit(parallel=True)
def _add_inplace_cpu(a, b):
    a = a.reshape(-1)
    b = b.reshape(-1)
    for i in prange(a.shape[0]):
        a[i] += b[i]


def add_inplace(a, b):
    """`a += b` for C-contiguous arrays of the same shape, threaded on CPU."""
    if get_array_module(a) is np:
        _add_inplace_cpu(a, b)
    else:
        a += b
    return a


class ADotGradientOperator:
    """
    Cached fused operator computing A_x * d/dx(psi) + A_y * d/dy(psi) with a
    centered finite-difference stencil and periodic boundaries, mirroring
    `abtem.finite_difference.LaplaceOperator`.

    Parameters
    ----------
    accuracy : int
        Centered finite-difference stencil accuracy (one of 2, 4, 6, 8).
    """

    def __init__(self, accuracy: int):
        self._accuracy = accuracy
        self._key = None
        self._stencil = None

    def get_stencil(self, waves, device: str = "cpu") -> Callable:
        key = (waves.sampling, waves.array.dtype, device)

        if key == self._key:
            return self._stencil

        self._stencil = _a_dot_gradient_stencil(
            self._accuracy,
            sampling=waves.sampling,
            dtype=waves.array.dtype.type,
            device=device,
        )
        self._key = key
        return self._stencil


@numba.jit(nopython=True, parallel=True)
def central_difference_gradient_pbc(X, dx=1.0, dy=1.0):
    """
    Compute the gradient of a 2D array using central differences with periodic boundary
    conditions and Numba.

    Parameters
    ----------
    X : numpy.ndarray
        Array of shape (..., N, M) where the last two dimensions are the 2D grid.
    dx : float
        Spacing between points in the x direction.
    dy : float
        Spacing between points in the y direction.

    Returns
    -------
    grad_x : numpy.ndarray
        Gradient of X with respect to x.
    grad_y : numpy.ndarray
        Gradient of X with respect to y.
    """
    original_shape = X.shape
    N, M = original_shape[-2], original_shape[-1]

    X = X.reshape(-1, N, M)
    grad_x = np.zeros_like(X)
    grad_y = np.zeros_like(X)

    for idx in prange(X.shape[0]):
        for i in range(N):
            for j in range(M):
                grad_x[idx, i, j] = (
                    X[idx, i, (j + 1) % M] - X[idx, i, (j - 1) % M]
                ) / (2 * dx)
                grad_y[idx, i, j] = (
                    X[idx, (i + 1) % N, j] - X[idx, (i - 1) % N, j]
                ) / (2 * dy)

    grad_x = grad_x.reshape(original_shape)
    grad_y = grad_y.reshape(original_shape)
    return grad_x, grad_y


@numba.jit(nopython=True, parallel=True)
def central_difference_gradient_cbc(X, dx=1.0, dy=1.0):
    """
    Compute the gradient of a 2D array using central differences with constant boundary
    conditions and Numba.

    Parameters
    ----------
    X : numpy.ndarray
        Array of shape (..., N, M) where the last two dimensions are the 2D grid.
    dx : float
        Spacing between points in the x direction.
    dy : float
        Spacing between points in the y direction.

    Returns
    -------
    grad_x : numpy.ndarray
        Gradient of X with respect to x.
    grad_y : numpy.ndarray
        Gradient of X with respect to y.
    """
    original_shape = X.shape
    N, M = original_shape[-2], original_shape[-1]

    X = X.reshape(-1, N, M)
    grad_x = np.zeros_like(X)
    grad_y = np.zeros_like(X)

    for idx in prange(X.shape[0]):
        for i in range(N):
            for j in range(M):
                if j == 0:
                    grad_x[idx, i, j] = (X[idx, i, j + 1] - X[idx, i, j]) / dx
                elif j == M - 1:
                    grad_x[idx, i, j] = (X[idx, i, j] - X[idx, i, j - 1]) / dx
                else:
                    grad_x[idx, i, j] = (X[idx, i, j + 1] - X[idx, i, j - 1]) / (2 * dx)

                if i == 0:
                    grad_y[idx, i, j] = (X[idx, i + 1, j] - X[idx, i, j]) / dy
                elif i == N - 1:
                    grad_y[idx, i, j] = (X[idx, i, j] - X[idx, i - 1, j]) / dy
                else:
                    grad_y[idx, i, j] = (X[idx, i + 1, j] - X[idx, i - 1, j]) / (2 * dy)

    grad_x = grad_x.reshape(original_shape)
    grad_y = grad_y.reshape(original_shape)

    return grad_x, grad_y


def apply_A_xy_dot_nabla_xy(A, wave_functions, sampling):
    r"""
    Compute the action of the operator $A_{xy} \cdot \nabla_{xy}$ on the wave functions
    using the central difference gradient.

    Parameters
    ----------
    A : numpy.ndarray
        Vector field of shape (2, N, M) representing the operator A.
    wave_functions : numpy.ndarray
        Array of shape (..., N, M) representing the wave functions.
    sampling : two floats
        Spacing between points in the x and y directions.

    Returns
    -------
    result : numpy.ndarray
        Result of the operation $A \cdot \nabla_{xy} \psi$.
    """
    grad_x, grad_y = central_difference_gradient_pbc(
        wave_functions, dx=sampling[0], dy=sampling[1]
    )

    A = np.broadcast_to(A, (2,) + wave_functions.shape[-2:])

    result = A[0] * grad_x + A[1] * grad_y

    return result
