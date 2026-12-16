import math

import cupy as cp  # type: ignore
import numpy as np


_SUM_RLE_KERNEL = r"""
// Segmented reduction: for each bin x, sum array[i, separators[x] : separators[x+1]]
// into result[i, x] for every batch element i.
//
// Grid: 1-D, one BLOCK per (bin, batch) pair -- blockIdx.x = i * n_bins + x,
// decoded below. This gives every batch row's contribution to every bin its
// own block (recruits n_bins * n_batch blocks instead of just n_bins
// threads), and within a block, blockDim.x threads cooperatively sum the
// bin's pixel segment via a strided read + shared-memory tree reduction,
// instead of one thread walking the whole segment serially. Both axes that
// actually scale with problem size (batch count and pixels-per-bin) get
// real parallelism; only n_bins, a small fixed detector-resolution
// parameter, does not need its own dimension.
//
// Template parameter T is the floating-point type (float or double).
// Both array and result must have the same type T. Dynamic shared memory
// must be sized to blockDim.x * sizeof(T) bytes by the launcher.
template<typename T>
__device__ __forceinline__ void sum_rle_impl(
    T* __restrict__ result,
    const T* __restrict__ array,
    const long long* __restrict__ separators,
    const int n_bins,
    const int n_batch,
    const long long n_selected   // second dimension of array (total selected pixels)
) {
    extern __shared__ unsigned char smem_raw[];
    T* smem = reinterpret_cast<T*>(smem_raw);

    const int x = blockIdx.x % n_bins;
    const int i = blockIdx.x / n_bins;
    if (i >= n_batch) return;

    const long long start = separators[x];
    const long long stop  = separators[x + 1];
    const T* row = array + (long long)i * n_selected;

    T s = (T)0;
    for (long long j = start + threadIdx.x; j < stop; j += blockDim.x) {
        s += row[j];
    }
    smem[threadIdx.x] = s;
    __syncthreads();

    for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            smem[threadIdx.x] += smem[threadIdx.x + offset];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        result[(long long)i * n_bins + x] = smem[0];
    }
}

extern "C" __global__ void sum_rle_f32(
    float* result, const float* array, const long long* separators,
    int n_bins, int n_batch, long long n_selected
) {
    sum_rle_impl<float>(result, array, separators, n_bins, n_batch, n_selected);
}

extern "C" __global__ void sum_rle_f64(
    double* result, const double* array, const long long* separators,
    int n_bins, int n_batch, long long n_selected
) {
    sum_rle_impl<double>(result, array, separators, n_bins, n_batch, n_selected);
}
"""

_sum_rle_f32 = None
_sum_rle_f64 = None


def _init_sum_rle_kernels():
    global _sum_rle_f32, _sum_rle_f64
    if _sum_rle_f32 is None:
        # no --std option: rely on each backend's default dialect, which tracks
        # CuPy's bundled headers (see finite_difference._init_laplace_stencil_kernels)
        mod = cp.RawModule(code=_SUM_RLE_KERNEL)
        _sum_rle_f32 = mod.get_function("sum_rle_f32")
        _sum_rle_f64 = mod.get_function("sum_rle_f64")


def sum_run_length_encoded(array, result, separators):
    """Sum run-length-encoded data into bins using a CuPy RawKernel.

    Parameters
    ----------
    array : cp.ndarray, shape (n_batch, n_selected), dtype float32 or float64
        The reindexed diffraction-pattern data (selected pixels only, in bin order).
    result : cp.ndarray, shape (n_batch, n_bins), same dtype as *array*
        Output array (must be pre-zeroed).
    separators : cp.ndarray, shape (n_bins + 1,), dtype int64
        Cumulative bin boundary offsets into the second axis of *array*.
    """
    assert array.ndim == 2
    assert result.ndim == 2
    assert result.shape[0] == array.shape[0]
    assert result.shape[1] == separators.shape[0] - 1

    n_batch, n_selected = array.shape
    n_bins = result.shape[1]

    if n_bins == 0 or n_batch == 0:
        return

    _init_sum_rle_kernels()

    dtype = array.dtype
    if dtype == cp.float64:
        kernel = _sum_rle_f64
        itemsize = 8
    else:
        kernel = _sum_rle_f32
        itemsize = 4

    array_c = cp.ascontiguousarray(array)
    result_c = cp.ascontiguousarray(result)
    sep_c = cp.ascontiguousarray(separators.astype(cp.int64, copy=False))

    # One block per (bin, batch) pair -- see _SUM_RLE_KERNEL's own comment
    # for why this replaces the former one-thread-per-bin design. `threads`
    # is the number of threads cooperating on a single bin's pixel sum via
    # the block-level shared-memory reduction in the kernel. Must stay a
    # power of two: the kernel's reduction halves the active thread count
    # each step (offset >>= 1) and only sums pairs at that stride, which is
    # only exhaustive when blockDim.x is a power of two.
    threads = 256
    assert threads & (threads - 1) == 0, (
        "the kernel's tree reduction requires a power-of-two block size"
    )
    grid = (n_bins * n_batch, 1, 1)
    block = (threads, 1, 1)
    shared_mem = threads * itemsize

    kernel(
        grid, block,
        (result_c, array_c, sep_c,
         np.int32(n_bins), np.int32(n_batch), np.int64(n_selected)),
        shared_mem=shared_mem,
    )

    # Copy back if ascontiguousarray made a fresh copy
    if result_c is not result:
        cp.copyto(result, result_c)


_INTERPOLATE_RADIAL_KERNEL = r"""
// Type-specialised round-to-nearest-int cast.  The f32 specialisation uses
// __float2int_rn directly rather than going through double, saving a pair of
// converts on every thread.
template<typename T> __device__ __forceinline__ int rn_cast(T x);
template<> __device__ __forceinline__ int rn_cast<float >(float  x) { return __float2int_rn(x);  }
template<> __device__ __forceinline__ int rn_cast<double>(double x) { return __double2int_rn(x); }

// Shared kernel body parameterised by floating-point type T.
// Instantiated as float (f32) and double (f64) below.
template<typename T>
__device__ __forceinline__ void interpolate_radial_impl(
    T* __restrict__ array,
    const T* __restrict__ positions,   // (n_atoms, 2) row-major -- (x, y) per atom
    const int* __restrict__ disk_indices,  // (n_disk, 2)  row-major
    const int* __restrict__ disk_counts,   // (n_atoms,) per-atom disk truncation
    const T sampling_0,
    const T sampling_1,
    const T* __restrict__ radial_gpts, // (n_radial,)
    const T* __restrict__ radial_funcs,// (n_atoms, n_radial) row-major
    const T* __restrict__ radial_deriv,// (n_atoms, n_radial) row-major
    const T dt,
    const T r0,
    const int n_radial,
    const int n_disk,
    const int n_atoms,
    const int rows,
    const int cols,
    const int chunk_offset
) {
    // x-dim: disk index,  y-dim: atom index
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= n_atoms || j >= n_disk) return;

    // disk_indices is sorted by physical radius (see
    // QuadratureProjectionIntegrals.integrate_on_grid) and may be a chunk of
    // the sorted disk starting at global offset chunk_offset. disk_counts[i]
    // is where atom i's contribution to the current slice drops below
    // cutoff_tolerance (a pixel at lateral distance r only receives a
    // non-negligible contribution if r <= sqrt(cutoff**2 - dz**2), with dz
    // the atom's distance to the slice). Stopping at disk_counts[i] instead
    // of the full disk mirrors the CPU kernel's truncation exactly.
    if (chunk_offset + j >= disk_counts[i]) return;

    T px = positions[i * 2];
    T py = positions[i * 2 + 1];

    int k = rn_cast<T>(px / sampling_0) + disk_indices[j * 2];
    int m = rn_cast<T>(py / sampling_1) + disk_indices[j * 2 + 1];

    if (k < 0 || k >= rows || m < 0 || m >= cols) return;

    T dx = (T)k * sampling_0 - px;
    T dy = (T)m * sampling_1 - py;
    T r  = sqrt(dx * dx + dy * dy);

    int idx = (int)floor(log(r / r0 + (T)1e-12) / dt);

    T val;
    int base = i * n_radial;
    if (idx < 0) {
        val = radial_funcs[base];
    } else if (idx < n_radial - 1) {
        T slope = radial_deriv[base + idx];
        val = radial_funcs[base + idx] + (r - radial_gpts[idx]) * slope;
    } else {
        return;
    }

    atomicAdd(&array[k * cols + m], val);
}

extern "C" __global__ void interpolate_radial_f32(
    float* array, const float* positions, const int* disk_indices,
    const int* disk_counts,
    float sampling_0, float sampling_1,
    const float* radial_gpts, const float* radial_funcs, const float* radial_deriv,
    float dt, float r0,
    int n_radial, int n_disk, int n_atoms, int rows, int cols, int chunk_offset
) {
    interpolate_radial_impl<float>(
        array, positions, disk_indices, disk_counts,
        sampling_0, sampling_1, radial_gpts, radial_funcs, radial_deriv,
        dt, r0, n_radial, n_disk, n_atoms, rows, cols, chunk_offset
    );
}

extern "C" __global__ void interpolate_radial_f64(
    double* array, const double* positions, const int* disk_indices,
    const int* disk_counts,
    double sampling_0, double sampling_1,
    const double* radial_gpts, const double* radial_funcs, const double* radial_deriv,
    double dt, double r0,
    int n_radial, int n_disk, int n_atoms, int rows, int cols, int chunk_offset
) {
    interpolate_radial_impl<double>(
        array, positions, disk_indices, disk_counts,
        sampling_0, sampling_1, radial_gpts, radial_funcs, radial_deriv,
        dt, r0, n_radial, n_disk, n_atoms, rows, cols, chunk_offset
    );
}
"""

_interpolate_radial_f32 = None
_interpolate_radial_f64 = None


def _init_interpolate_radial_kernels():
    global _interpolate_radial_f32, _interpolate_radial_f64
    if _interpolate_radial_f32 is None:
        mod = cp.RawModule(code=_INTERPOLATE_RADIAL_KERNEL)
        # f32 is the sentinel tested above, so it is published last: a thread
        # that sees it set must also find f64.
        _interpolate_radial_f64 = mod.get_function("interpolate_radial_f64")
        _interpolate_radial_f32 = mod.get_function("interpolate_radial_f32")


#: CUDA limits gridDim.y to 65535 blocks, and the atoms are on that axis: the
#: radial and the skew kernel both launch the atoms along y, so more than this
#: many atoms of one element in a slice go in several launches.
_MAX_ATOMS_PER_LAUNCH = 65535


def interpolate_radial_functions(
    array,
    positions,
    disk_indices,
    disk_counts,
    sampling,
    radial_gpts,
    radial_functions,
    radial_derivative,
    chunk_offset=0,
):
    """Launch the radial-interpolation CUDA kernel.

    ``disk_indices`` may be a chunk of the radius-sorted disk starting at
    global index ``chunk_offset`` (see integrate_on_grid in integrals.py,
    which iterates memory-bounded chunks). ``disk_counts`` gives the
    per-atom global truncation index into the sorted disk; threads with
    ``chunk_offset + j >= disk_counts[i]`` exit immediately, mirroring the
    CPU kernel's per-atom lateral-cutoff truncation.
    """
    if len(positions) == 0:
        return array

    if len(positions) > _MAX_ATOMS_PER_LAUNCH:
        # The atoms are on the y axis of the grid, whose size CUDA limits to 65535
        # blocks. The kernel adds into the array atomically, so the chunks of atoms
        # of successive launches add up to the result of one. The kernel indexes the
        # radial functions and their derivatives by the atom's place in the launch,
        # so these are sliced with the atoms.
        for start in range(0, len(positions), _MAX_ATOMS_PER_LAUNCH):
            stop = start + _MAX_ATOMS_PER_LAUNCH
            interpolate_radial_functions(
                array,
                positions[start:stop],
                disk_indices,
                disk_counts[start:stop],
                sampling,
                radial_gpts,
                radial_functions[start:stop],
                radial_derivative[start:stop],
                chunk_offset=chunk_offset,
            )
        return array

    _init_interpolate_radial_kernels()

    n_disk = disk_indices.shape[0]
    n_atoms = positions.shape[0]
    n_radial = radial_gpts.shape[0]
    rows, cols = array.shape

    dt = (cp.log(radial_gpts[-1] / radial_gpts[0]) / (n_radial - 1)).item()
    r0 = float(radial_gpts[0].item())

    # Dispatch to the float32 or float64 kernel based on the array dtype.
    # The array dtype is set by the abtem 'precision' config key via get_dtype().
    dtype = array.dtype
    if dtype == cp.float64:
        fp = cp.float64
        kernel = _interpolate_radial_f64
    else:
        fp = cp.float32
        kernel = _interpolate_radial_f32

    # x-axis carries disk_indices (can be hundreds of millions → needs
    # gridDim.x limit of 2^31-1); y-axis carries positions (atoms of a slab within
    # the cutoff of a slice: more than the gridDim.y limit of 65535 for a large
    # slab, which the caller above splits into launches).
    block = (256, 1, 1)
    grid = (math.ceil(n_disk / 256), n_atoms, 1)

    # Ensure contiguous arrays with the target floating-point type.  The kernel
    # reads positions with stride 2 ((x, y) per atom), so we pass the (n_atoms, 2)
    # slice directly — no need to pad with a dummy z column.
    # copy=False avoids an unnecessary GPU allocation when the array is already
    # the right dtype (which is the common case for all arrays except radial_gpts,
    # which the caller should pre-convert — see integrate_on_grid in integrals.py).
    positions_xy = cp.ascontiguousarray(positions[:, :2].astype(fp, copy=False))
    disk_i32 = cp.ascontiguousarray(disk_indices.astype(cp.int32, copy=False))
    counts_i32 = cp.ascontiguousarray(disk_counts.astype(cp.int32, copy=False))
    rg = cp.ascontiguousarray(radial_gpts.astype(fp, copy=False))
    rf = cp.ascontiguousarray(radial_functions.astype(fp, copy=False))
    rd = cp.ascontiguousarray(radial_derivative.astype(fp, copy=False))

    kernel(
        grid, block,
        (array, positions_xy, disk_i32, counts_i32,
         fp(sampling[0]), fp(sampling[1]),
         rg, rf, rd,
         fp(dt), fp(r0),
         np.int32(n_radial), np.int32(n_disk), np.int32(n_atoms),
         np.int32(rows), np.int32(cols), np.int32(chunk_offset)),
    )


_INTERPOLATE_RADIAL_SKEW_KERNEL = r"""
template<typename T> __device__ __forceinline__ int rn_cast(T x);
template<> __device__ __forceinline__ int rn_cast<float>(float x) {
    return __float2int_rn(x);
}
template<> __device__ __forceinline__ int rn_cast<double>(double x) {
    return __double2int_rn(x);
}

// The skew-grid version of interpolate_radial_impl, following the CPU kernel
// interpolate_radial_functions_skew (abtem/integrals.py) line by line. Pixel
// (k, m) sits at Cartesian k * a1 + m * a2; inv_jacobian (j00 j01; j10 j11)
// maps an atom's Cartesian position to fractional pixel coordinates, which are
// rounded to the nearest pixel as the CPU kernel rounds them (half to even).
template<typename T>
__device__ __forceinline__ void interpolate_radial_skew_impl(
    T* __restrict__ array,
    const T* __restrict__ positions,       // (n_atoms, 2) row-major
    const int* __restrict__ disk_indices,  // (n_disk, 2) row-major, sorted by radius
    const int* __restrict__ disk_counts,   // (n_atoms,) global truncation index
    const T a1x, const T a1y, const T a2x, const T a2y,
    const T j00, const T j01, const T j10, const T j11,
    const T* __restrict__ radial_gpts,
    const T* __restrict__ radial_funcs,    // (n_atoms, n_radial) row-major
    const T* __restrict__ radial_deriv,    // (n_atoms, n_radial) row-major
    const T dt,
    const T r0,
    const int n_radial,
    const int n_disk,
    const int n_atoms,
    const int rows,
    const int cols,
    const int chunk_offset
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= n_atoms || j >= n_disk) return;
    if (chunk_offset + j >= disk_counts[i]) return;

    T xi = positions[i * 2];
    T yi = positions[i * 2 + 1];

    int px = rn_cast<T>(j00 * xi + j01 * yi);
    int py = rn_cast<T>(j10 * xi + j11 * yi);

    int k = px + disk_indices[j * 2];
    int m = py + disk_indices[j * 2 + 1];

    if (k < 0 || k >= rows || m < 0 || m >= cols) return;

    T rx = (T)k * a1x + (T)m * a2x - xi;
    T ry = (T)k * a1y + (T)m * a2y - yi;
    T r  = sqrt(rx * rx + ry * ry);

    int idx = (int)floor(log(r / r0 + (T)1e-12) / dt);

    T val;
    int base = i * n_radial;
    if (idx < 0) {
        val = radial_funcs[base];
    } else if (idx < n_radial - 1) {
        T slope = radial_deriv[base + idx];
        val = radial_funcs[base + idx] + (r - radial_gpts[idx]) * slope;
    } else {
        return;
    }

    atomicAdd(&array[k * cols + m], val);
}

#define SKEW_KERNEL(NAME, T)                                                   \
extern "C" __global__ void NAME(                                               \
    T* array, const T* positions, const int* disk_indices,                     \
    const int* disk_counts,                                                    \
    T a1x, T a1y, T a2x, T a2y, T j00, T j01, T j10, T j11,                    \
    const T* radial_gpts, const T* radial_funcs, const T* radial_deriv,        \
    T dt, T r0,                                                                \
    int n_radial, int n_disk, int n_atoms, int rows, int cols, int chunk_offset \
) {                                                                            \
    interpolate_radial_skew_impl<T>(                                           \
        array, positions, disk_indices, disk_counts,                           \
        a1x, a1y, a2x, a2y, j00, j01, j10, j11,                                \
        radial_gpts, radial_funcs, radial_deriv,                               \
        dt, r0, n_radial, n_disk, n_atoms, rows, cols, chunk_offset            \
    );                                                                         \
}

SKEW_KERNEL(interpolate_radial_skew_f32, float)
SKEW_KERNEL(interpolate_radial_skew_f64, double)
"""

_interpolate_radial_skew_f32 = None
_interpolate_radial_skew_f64 = None

def _init_interpolate_radial_skew_kernels():
    global _interpolate_radial_skew_f32, _interpolate_radial_skew_f64
    if _interpolate_radial_skew_f32 is None:
        mod = cp.RawModule(code=_INTERPOLATE_RADIAL_SKEW_KERNEL)
        # f32 is the sentinel tested above, so it is published last: a thread
        # that sees it set must also find f64.
        _interpolate_radial_skew_f64 = mod.get_function("interpolate_radial_skew_f64")
        _interpolate_radial_skew_f32 = mod.get_function("interpolate_radial_skew_f32")


def interpolate_radial_functions_skew(
    array,
    positions,
    disk_indices,
    disk_counts,
    sampling_vectors,
    inv_jacobian,
    radial_gpts,
    radial_functions,
    radial_derivative,
    chunk_offset=0,
):
    """Launch the skew-grid radial-interpolation CUDA kernel (abTEM issue #599).

    The CuPy counterpart of the numba kernel
    ``abtem.integrals.interpolate_radial_functions_skew``, with the same
    arguments; ``sampling_vectors`` (the rows a1, a2) and ``inv_jacobian``
    (the inverse of ``sampling_vectors.T``) are small host arrays. As for
    :func:`interpolate_radial_functions`, ``disk_indices`` may be a chunk of the
    radius-sorted disk starting at global index ``chunk_offset``, and
    ``disk_counts`` gives each atom's global truncation index.
    """
    if len(positions) == 0 or len(disk_indices) == 0:
        return array

    _init_interpolate_radial_skew_kernels()

    n_disk = disk_indices.shape[0]
    n_atoms = positions.shape[0]
    n_radial = radial_gpts.shape[0]
    rows, cols = array.shape

    dt = (cp.log(radial_gpts[-1] / radial_gpts[0]) / (n_radial - 1)).item()
    r0 = float(radial_gpts[0].item())

    if array.dtype == cp.float64:
        fp = cp.float64
        kernel = _interpolate_radial_skew_f64
    else:
        fp = cp.float32
        kernel = _interpolate_radial_skew_f32

    block = (256, 1, 1)

    positions_xy = cp.ascontiguousarray(positions[:, :2].astype(fp, copy=False))
    disk_i32 = cp.ascontiguousarray(disk_indices.astype(cp.int32, copy=False))
    counts_i32 = cp.ascontiguousarray(disk_counts.astype(cp.int32, copy=False))
    rg = cp.ascontiguousarray(radial_gpts.astype(fp, copy=False))
    rf = cp.ascontiguousarray(radial_functions.astype(fp, copy=False))
    rd = cp.ascontiguousarray(radial_derivative.astype(fp, copy=False))

    sv = np.asarray(sampling_vectors, dtype=float)
    ij = np.asarray(inv_jacobian, dtype=float)

    # The atoms are launched along gridDim.y, which is limited to 65535: a slice
    # with more atoms of one element than that goes in consecutive launches of
    # row-slices of the per-atom arrays (the kernel indexes them from 0).
    for first in range(0, n_atoms, _MAX_ATOMS_PER_LAUNCH):
        last = min(first + _MAX_ATOMS_PER_LAUNCH, n_atoms)
        kernel(
            (math.ceil(n_disk / 256), last - first, 1), block,
            (array, positions_xy[first:last], disk_i32, counts_i32[first:last],
             fp(sv[0, 0]), fp(sv[0, 1]), fp(sv[1, 0]), fp(sv[1, 1]),
             fp(ij[0, 0]), fp(ij[0, 1]), fp(ij[1, 0]), fp(ij[1, 1]),
             rg, rf[first:last], rd[first:last],
             fp(dt), fp(r0),
             np.int32(n_radial), np.int32(n_disk), np.int32(last - first),
             np.int32(rows), np.int32(cols), np.int32(chunk_offset)),
        )
    return array


def interpolate_bilinear(x, v, u, vw, uw):
    B, H, W = x.shape
    out_H, out_W = v.shape
    y = cp.empty((B, out_H, out_W), dtype=x.dtype)

    cp.ElementwiseKernel(
        "raw T x, S v, S u, T vw, T uw, S H, S W, S outsize",
        "T y",
        """
        // indices
        S v0 = v;
        S v1 = min(v + 1, (S)(H - 1));
        S u0 = u;
        S u1 = min(u + 1, (S)(W - 1));
        // weights
        T w0 = (1 - vw) * (1 - uw);
        T w1 = (1 - vw) * uw;
        T w2 = vw * (1 - uw);
        T w3 = vw * uw;
        // fetch
        S offset = i / outsize * H * W;
        T px0 = x[offset + v0 * W + u0];
        T px1 = x[offset + v0 * W + u1];
        T px2 = x[offset + v1 * W + u0];
        T px3 = x[offset + v1 * W + u1];
        // interpolate
        y = (w0 * px0 + w1 * px1) + (w2 * px2 + w3 * px3);
        """,
        "resize_images_interpolate_bilinear",
    )(x, v, u, vw, uw, H, W, out_H * out_W, y)

    return y
