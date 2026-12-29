"""Functions of a Hermitian operator applied to a wave, by a Lanczos iteration.

The exact one-way root of the multislice operator, ``F = sqrt(k^2 + laplacian +
2 k sigma V) - k``, is a function of the Hermitian operator ``O = laplacian / (2 k) +
sigma V``. Its action on a wave is evaluated here in the Krylov space of the wave and
the operator, one application of the operator per iteration, rather than as a
truncated Taylor series, which diverges where ``2 O / k`` reaches 1.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from abtem.core.backend import asnumpy, cp, get_array_module


def inner(a, b, xp):
    """Per-member inner product over the last two axes, shape (B,)."""
    return xp.sum(xp.conj(a) * b, axis=(-2, -1))


_NOT_PROPAGATING_MESSAGE = (
    "The operator has eigenvalues at or below the edge of the propagating "
    "band (an exceptionally strong potential); lower propagating_cutoff or "
    "use a finer slicing."
)


def _check_propagating(argument) -> None:
    """Refuse eigenvalues outside the propagating band. Eigenvalues on a device are
    not checked here, which would wait for the device at every iteration: there the
    function is NaN or infinite beyond the band, and `_lanczos_device` checks that the
    coefficients are finite with the transfer it makes anyway."""
    if isinstance(argument, np.ndarray) and argument.min() <= 0.0:
        raise NotImplementedError(_NOT_PROPAGATING_MESSAGE)


def _root(values, k):
    """``sqrt(1 + 2 t / k)`` of the eigenvalues, checked to be propagating."""
    argument = 1.0 + 2.0 * values / k
    _check_propagating(argument)
    return np.sqrt(argument)


def _step(root, k, thickness, reference):
    return np.exp(1j * thickness * (k * root - reference))


def _excess(values, root):
    """``k (sqrt(1 + 2 t / k) - 1)`` as ``2 t / (sqrt(1 + 2 t / k) + 1)``: the
    difference of two numbers of the size of ``k`` is not formed."""
    return 2.0 * values / (root + 1.0)


def exponential_of_root(
    k: float, thickness: float, reference: float | None = None
) -> Callable:
    """``t -> exp(i dz (k sqrt(1 + 2 t / k) - reference))``, the step of one slice;
    the reference wave number is ``k`` unless a tilted wave, stored without the carrier
    of its direction, takes out its own."""
    reference = k if reference is None else reference

    def function(values):
        return _step(_root(values, k), k, thickness, reference)

    return function


def excess_wave_number(k: float) -> Callable:
    """``t -> k (sqrt(1 + 2 t / k) - 1)``, the local wave number operator less ``k``.

    The backscatter is the difference of the wave numbers of two slices, so ``k`` drops
    out. Left in, it makes each function about ``k`` times the wave, and the difference
    of two of them has an absolute error of ``k`` times the rounding of the precision:
    in single precision ``k = 90`` rad/Å at 30 keV gave a specular reflection of
    graphene (0.25 Å sampling, slices of 0.02 Å) 5e-14 to 1e-13 of the incident
    intensity where it is 1e-14. Without it the functions are of the size of the
    difference."""

    def function(values):
        return _excess(values, _root(values, k)).astype(complex)

    return function


def step_and_current_wave_number(
    k: float, thickness: float, reference: float | None = None
) -> Callable:
    """The step of :func:`exponential_of_root` and the wave number of the same slice
    (:func:`excess_wave_number`) acting on the stepped wave, ``excess * step``, stacked,
    (2, B, m). The wave number of a slice acts on the wave that its step made, a
    function of the same operator of the wave before it, so both come from one Krylov
    space (:func:`lanczos_function`, ``outputs``), and from one evaluation: the
    eigenvalues are checked once, and on a device each kernel counts."""
    reference = k if reference is None else reference

    def function(values):
        root = _root(values, k)
        step = _step(root, k, thickness, reference)
        return _stack_of(values)([step, _excess(values, root) * step])

    function.outputs = 2
    return function


def inverse_wave_number(k: float) -> Callable:
    """``t -> 1 / (k sqrt(1 + 2 t / k))``."""

    def function(values):
        argument = 1.0 + 2.0 * values / k
        _check_propagating(argument)
        return (1.0 / (k * np.sqrt(argument))).astype(complex)

    return function


def lanczos_function(
    a0,
    apply: Callable,
    function: Callable,
    tolerance: float | Sequence[float],
    max_iterations: int,
    xp,
):
    """
    ``function(O) a0`` for every member of the batch ``a0``, of shape (B, nx, ny).

    ``function`` maps the eigenvalues (B, m) of the small tridiagonal matrices to
    complex values of the same shape. Or it is a callable with an attribute
    ``outputs``, the number of functions, that returns their values stacked,
    (outputs, B, m): several functions are evaluated in the one Krylov space (a list of
    results), at the cost of one function more per iteration, not of one application
    of the operator more; they share what they compute, and on a device the kernels,
    which is what an iteration costs there. Each is converged to its own entry of
    ``tolerance``, a sequence of ``outputs`` numbers (or one number for all).

    One application of the Hermitian operator ``apply`` per iteration. On the host the
    basis is fully reorthogonalised (the number of iterations is small); on a device
    the three-term recurrence alone gives the same result to rounding
    (:func:`_lanczos_device`). The small tridiagonal matrices are diagonalised in
    double precision, on the host, or with CuPy on the device for a batch of at least
    32 members.

    The iteration stops when the coefficients on the Krylov basis change by less than
    ``tolerance``.

    Two implementations of the same iteration: on the host a loop over the basis (BLAS
    threads on products this small cost more than they gain), and on a device the basis
    in one array, with batched products, a normalisation that stays on the device and
    one transfer to the host per iteration, since there the cost is the number of
    kernels and of transfers, not the arithmetic.
    """
    implementation = _lanczos_host if xp is np else _lanczos_device
    return implementation(a0, apply, function, tolerance, max_iterations, xp)


def _functions_and_tolerances(function, tolerance):
    """Whether a single function was given, a function ``evaluate`` of the eigenvalues
    (B, m) to the values of all functions, (n, B, m), and the tolerances (n,) of
    :func:`lanczos_function`."""
    outputs = getattr(function, "outputs", None)
    if outputs is not None:  # one callable that returns all of them, stacked
        single, count, evaluate = False, int(outputs), function
    else:
        single, count = True, 1

        def evaluate(values):
            return function(values)[None]

    tolerances = np.asarray(tolerance, dtype=np.float64)
    if tolerances.ndim and tolerances.shape != (count,):
        raise ValueError("one tolerance for each function")
    return single, evaluate, np.broadcast_to(tolerances, (count,)).copy()


def _stack_of(array):
    """The ``stack`` of the array module of an array (CuPy's)."""
    return get_array_module(array).stack


def _lanczos_host(
    a0,
    apply: Callable,
    function: Callable,
    tolerance: float | Sequence[float],
    max_iterations: int,
    xp,
):
    """
    ``function(O) a0`` for every member of the batch ``a0``, of shape (B, nx, ny), and
    every function of a stacked ``function`` (a list of results), as
    :func:`lanczos_function`.

    One application of the Hermitian operator ``apply`` per iteration, with full
    reorthogonalisation (the number of iterations is small). The small tridiagonal
    matrices are diagonalised on the host, in double precision.

    The iteration stops when the coefficients on the Krylov basis change by less than
    ``tolerance``.
    """
    from abtem.finite_difference import NotConvergedError

    single, evaluate, tolerances = _functions_and_tolerances(function, tolerance)
    dtype = a0.dtype
    real_dtype = np.empty(0, dtype=dtype).real.dtype
    norm0 = xp.sqrt(inner(a0, a0, xp).real)
    norm0_host = asnumpy(norm0).astype(np.float64)
    if (norm0_host == 0).all():
        zeros = [xp.zeros_like(a0) for _ in tolerances]
        return zeros[0] if single else zeros

    safe = xp.asarray(np.where(norm0_host > 0, norm0_host, 1.0).astype(real_dtype))
    basis = [a0 / safe[:, None, None]]
    alphas, betas = [], []
    coefficients_previous = None

    for _ in range(max_iterations):
        w = apply(basis[-1])
        alpha = asnumpy(inner(basis[-1], w, xp).real).astype(np.float64)
        w = w - xp.asarray(alpha.astype(real_dtype))[:, None, None] * basis[-1]
        if betas:
            w = w - xp.asarray(betas[-1].astype(real_dtype))[:, None, None] * basis[-2]
        for vector in basis:
            w = w - inner(vector, w, xp)[:, None, None] * vector
        alphas.append(alpha)

        size = len(alphas)
        tridiagonal = np.zeros((a0.shape[0], size, size))
        index = np.arange(size)
        tridiagonal[:, index, index] = np.stack(alphas, axis=1)
        if betas:
            off = np.stack(betas, axis=1)
            tridiagonal[:, index[:-1], index[1:]] = off
            tridiagonal[:, index[1:], index[:-1]] = off
        values, vectors = np.linalg.eigh(tridiagonal)

        coefficients = np.einsum(
            "bij,nbj,bj->nbi", vectors, evaluate(values), vectors[:, 0, :].conj()
        )

        if coefficients_previous is not None:
            padded = np.pad(coefficients_previous, ((0, 0), (0, 0), (0, 1)))
            change = np.linalg.norm(coefficients - padded, axis=2).max(axis=1)
            if (change < tolerances).all():
                break

        beta = asnumpy(xp.sqrt(inner(w, w, xp).real)).astype(np.float64)
        if (beta < 1e-14).all():
            break
        betas.append(beta)
        basis.append(
            w
            / xp.asarray(np.where(beta > 1e-14, beta, 1.0).astype(real_dtype))[
                :, None, None
            ]
        )
        coefficients_previous = coefficients
    else:
        raise NotConvergedError(
            f"the Lanczos iteration did not converge to {tolerances} in "
            f"{max_iterations} iterations"
        )

    results = []
    for function_coefficients in coefficients:
        result = xp.zeros_like(a0)
        for j, vector in enumerate(basis[: function_coefficients.shape[1]]):
            weight = xp.asarray(
                (function_coefficients[:, j] * norm0_host).astype(dtype)
            )
            result = result + weight[:, None, None] * vector
        results.append(result)
    return results[0] if single else results


# the batch from which CuPy diagonalises the tridiagonal matrices on the device
_DEVICE_EIGH_MEMBERS = 32


def _lanczos_device(
    a0,
    apply: Callable,
    function: Callable,
    tolerance: float | Sequence[float],
    max_iterations: int,
    xp,
    diagonalise_on_device: bool | None = None,
):
    """
    ``function(O) a0`` for every member of the batch ``a0``, of shape (B, nx, ny), and
    every function of a stacked ``function`` (a list of results), as
    :func:`_lanczos_host`, with the cost of a device in mind: the number of kernels and
    of transfers, and the host work that the device waits for, not the arithmetic.

    The basis is one array, and everything that the next iteration needs stays on the
    device. It is not reorthogonalised: a function of the operator needs only the
    three-term recurrence, which gives the result of a reorthogonalised iteration to
    rounding (also for oscillatory functions, as is known of Lanczos approximations of
    matrix functions; see the tests), and it spares the reads of the whole basis, four
    per iteration, the biggest cost on a GPU after the host work. The small
    tridiagonal matrices are diagonalised on the device too, when ``xp`` is CuPy and the
    batch has at least 32 members (or ``diagonalise_on_device`` is true): a batch of
    hundreds of them costs more on the host than an iteration on the device, and then
    the only transfer of an iteration is one pair of numbers, for the convergence.
    Otherwise they are diagonalised on the host in double precision, with a transfer of
    the diagonal element and the norm of the residual per iteration. ``function`` is
    evaluated on the eigenvalues, of the array module of ``xp`` when they are
    diagonalised on the device.
    """
    from abtem.finite_difference import NotConvergedError

    single, evaluate, tolerances = _functions_and_tolerances(function, tolerance)
    if diagonalise_on_device is None:
        # the host takes about 8 us per matrix of a batch (europa: 2.0 ms for 256), the
        # device about 0.5 ms for any batch (cuSOLVER, a few kernels): it wins above
        # some tens of members, and loses for a single wave (0.06 ms on the host)
        diagonalise_on_device = (
            cp is not None and xp is cp and a0.shape[0] >= _DEVICE_EIGH_MEMBERS
        )
    dtype = a0.dtype
    real_dtype = np.empty(0, dtype=dtype).real.dtype
    members, shape = a0.shape[0], a0.shape[1:]
    norm0 = xp.sqrt(inner(a0, a0, xp).real)
    # the Krylov basis of every member, (members, iterations + 1, nx * ny), grown on
    # demand (ten iterations are typical); a member with nothing in it stays zero
    size_xy = shape[0] * shape[1]
    basis = xp.zeros((members, min(16, max_iterations + 1), size_xy), dtype)
    basis[:, 0] = (
        a0 / xp.where(norm0 > 0, norm0, 1.0).astype(real_dtype)[:, None, None]
    ).reshape(members, size_xy)
    coefficients_previous = None
    device_tolerances = xp.asarray(tolerances)
    if diagonalise_on_device:
        tridiagonal = xp.zeros((members, max_iterations, max_iterations), np.float64)
    else:
        alphas, betas = [], []
    beta_last = None  # the norm of the residual of the iteration before

    for step in range(max_iterations):
        if step + 1 >= basis.shape[1]:
            bigger = xp.zeros(
                (members, min(2 * basis.shape[1], max_iterations + 1), size_xy), dtype
            )
            bigger[:, : basis.shape[1]] = basis
            basis = bigger
        vector = basis[:, step]
        w = apply(vector.reshape((members,) + shape)).reshape(members, size_xy)
        # the three-term recurrence: w = O v_j - alpha v_j - beta_(j-1) v_(j-1)
        alpha = xp.sum(xp.conj(vector) * w, axis=-1).real
        w = w - alpha.astype(real_dtype)[:, None] * vector
        if step > 0:
            w = w - beta_last.astype(real_dtype)[:, None] * basis[:, step - 1]
        beta_device = xp.sqrt(xp.sum(xp.abs(w) ** 2, axis=-1))
        size = step + 1

        if diagonalise_on_device:
            tridiagonal[:, step, step] = alpha
            if step > 0:
                tridiagonal[:, step - 1, step] = beta_last
                tridiagonal[:, step, step - 1] = beta_last
            if step < 2:
                # too early to have converged: no diagonalisation and no transfer (a
                # member that has closed its Krylov space goes on with zero vectors,
                # which add nothing)
                basis[:, step + 1] = (
                    w / xp.where(beta_device > 1e-14, beta_device, 1.0)[:, None]
                )
                beta_last = beta_device
                continue
            values, eigenvectors = xp.linalg.eigh(
                xp.ascontiguousarray(tridiagonal[:, :size, :size])
            )
            # the coefficients of all the functions in one product
            coefficients = xp.matmul(
                eigenvectors[None] * evaluate(values)[:, :, None, :],
                eigenvectors[:, 0, :].conj()[None, :, :, None],
            )[..., 0]
            if coefficients_previous is None:
                change = xp.full((), np.inf)
            else:
                difference = coefficients.copy()
                difference[..., :-1] -= coefficients_previous
                change = (
                    xp.linalg.norm(difference, axis=2).max(axis=1) / device_tolerances
                ).max()
            largest_beta = beta_device.max()
            # the eigenvalues of the device are checked here (see _check_propagating)
            finite = xp.isfinite(coefficients).all()
            stats = asnumpy(
                xp.stack(
                    [
                        change.astype(np.float64),
                        largest_beta.astype(np.float64),
                        finite.astype(np.float64),
                    ]
                )
            )
            if not stats[2]:
                raise NotImplementedError(_NOT_PROPAGATING_MESSAGE)
            converged, closed = stats[0] < 1.0, stats[1] < 1e-14
        else:
            host = asnumpy(xp.stack([alpha, beta_device])).astype(np.float64)
            alphas.append(host[0])
            beta = host[1]
            matrix = np.zeros((members, size, size))
            index = np.arange(size)
            matrix[:, index, index] = np.stack(alphas, axis=1)
            if betas:
                off = np.stack(betas, axis=1)
                matrix[:, index[:-1], index[1:]] = off
                matrix[:, index[1:], index[:-1]] = off
            values, eigenvectors = np.linalg.eigh(matrix)
            coefficients = np.einsum(
                "bij,nbj,bj->nbi",
                eigenvectors,
                evaluate(values),
                eigenvectors[:, 0, :].conj(),
            )
            converged = False
            if coefficients_previous is not None:
                difference = coefficients.copy()
                difference[..., :-1] -= coefficients_previous
                converged = bool(
                    (np.linalg.norm(difference, axis=2).max(axis=1) < tolerances).all()
                )
            closed = (beta < 1e-14).all()
            if not (converged or closed):
                betas.append(beta)

        if converged or closed:
            break
        basis[:, step + 1] = (
            w / xp.where(beta_device > 1e-14, beta_device, 1.0)[:, None]
        )
        coefficients_previous = coefficients
        beta_last = beta_device
    else:
        raise NotConvergedError(
            f"the Lanczos iteration did not converge to {tolerances} in "
            f"{max_iterations} iterations"
        )

    # the results: one contraction for each function (and, if the coefficients are on
    # the host, one transfer to the device)
    weights = (
        xp.asarray(coefficients).astype(dtype) * norm0.astype(dtype)[None, :, None]
    )
    stacked = xp.matmul(weights[:, :, None, :], basis[None, :, : weights.shape[2], :])[
        :, :, 0, :
    ]
    results = [stacked[i].reshape((members,) + shape) for i in range(len(tolerances))]
    return results[0] if single else results
