from __future__ import annotations

import copy
import io
import itertools
import numbers
import warnings
from abc import ABCMeta, abstractmethod
from bisect import bisect_left
from functools import lru_cache
from typing import TYPE_CHECKING, Self

import dask
import numpy as np
from ase import Atom, Atoms, units
from ase.data import chemical_symbols
from numba import jit
from scipy.interpolate import interp1d
from scipy.special import spherical_jn

try:
    # sph_harm_y is the non-deprecated replacement for sph_harm, available
    # since scipy 1.15; sph_harm itself is removed in scipy 1.17.
    from scipy.special import sph_harm_y
except ImportError:
    from scipy.special import sph_harm

    def sph_harm_y(n, m, theta, phi):
        return sph_harm(m, n, phi, theta)


from abtem.array import ArrayObject
from abtem.core import backend
from abtem.core.axes import AxisMetadata, OrdinalAxis
from abtem.core.backend import (
    asnumpy,
    copy_to_device,
    cp,
    get_array_module,
)
from abtem.core.chunks import _ceil_to_multiple, estimate_scan_batch_size, validate_chunks
from abtem.core.diagnostics import TqdmWrapper
from abtem.core.complex import abs2, complex_exponential
from abtem.core.electron_configurations import electron_configurations
from abtem.core.energy import (
    Accelerator,
    HasAcceleratorMixin,
    energy2sigma,
    energy2wavelength,
    relativistic_mass_correction,
)
from abtem.core.fft import fft2, fft2_convolve, fft_shift_kernel, ifft2
from abtem.core.grid import Grid, HasGrid2DMixin, polar_spatial_frequencies
from abtem.core.utils import CopyMixin, get_dtype
from abtem.detectors import IonizationDetector
from abtem.integrals import _device_cache_key
from abtem.measurements import (
    Images,
    RealSpaceLineProfiles,
    _polar_detector_bins,
    _scan_axes,
)

if TYPE_CHECKING:
    from abtem.measurements import BaseMeasurements
    from abtem.potentials.iam import BasePotential
    from abtem.prism.s_matrix import SMatrix
    from abtem.slicing import SliceIndexedAtoms
    from abtem.waves import Waves

azimuthal_number = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4, "h": 5, "i": 6}
azimuthal_letter = {value: key for key, value in azimuthal_number.items()}


def config_str_to_config_tuples(config_str):
    """Parse an electron configuration string (e.g. "1s2 2s2 2p6") into a list of
    (n, l, occupancy) tuples."""
    config_tuples = []
    for subshell_string in config_str.split(" "):
        config_tuples.append(
            (
                int(subshell_string[0]),
                azimuthal_number[subshell_string[1]],
                int(subshell_string[2]),
            )
        )
    return config_tuples


def config_tuples_to_config_str(config_tuples):
    """Convert a list of (n, l, occupancy) tuples back to an electron configuration
    string (e.g. "1s2 2s2 2p6")."""
    config_str = []
    for n, ell, occ in config_tuples:
        config_str.append(str(n) + azimuthal_letter[ell] + str(occ))
    return " ".join(config_str)


def remove_electron_from_config_str(config_str, n, ell):
    """Remove one electron from the (n, l) subshell in the given configuration string
    and return the updated configuration string."""
    config_tuples = []
    for shell in config_str_to_config_tuples(config_str):
        if shell[:2] == (n, ell):
            config_tuples.append(shell[:2] + (shell[2] - 1,))
        else:
            config_tuples.append(shell)
    return config_tuples_to_config_str(config_tuples)


def check_valid_quantum_number(Z, n, ell):
    """Validate that the quantum numbers (n, l) correspond to an occupied subshell
    for element with atomic number Z. Raises RuntimeError if invalid."""
    symbol = chemical_symbols[Z]
    config_tuple = config_str_to_config_tuples(electron_configurations[symbol])

    if not any([shell[:2] == (n, ell) for shell in config_tuple]):
        raise RuntimeError(
            f"Quantum numbers (n, ell) = ({n}, {ell}) not valid for element {symbol}"
        )


class RadialWavefunction:
    def __init__(
        self,
        n: int | None,
        l: int,
        energy: float,
        radial_grid: np.ndarray,
        radial_values: np.ndarray,
    ):
        self._n = n
        self._l = l
        self._energy = energy

        if energy >= 0.0:
            if n is not None:
                raise ValueError()
        else:
            if n is None:
                raise ValueError()

        self._radial_grid = radial_grid
        self._radial_values = radial_values
        self._interpolator = None

    def __call__(self, r):
        # Built once and reused: the overlap integral evaluates each radial
        # function several times, and the continuum grid can hold millions of
        # points at low continuum energy.
        if self._interpolator is None:
            self._interpolator = interp1d(
                self._radial_grid,
                self._radial_values,
                kind=2,
                fill_value="extrapolate",
            )
        return self._interpolator(r)

    @property
    def bound(self):
        # Continuum states carry n=None, so comparing n to 0 raised TypeError.
        return self._n is not None

    @property
    def energy(self):
        return self._energy

    @property
    def radial_grid(self):
        return self._radial_grid

    @property
    def n(self):
        return self._n

    @property
    def l(self):
        return self._l

    def to_lineprofiles(self, sampling=0.01):
        r = np.arange(0, self._radial_grid[-1], sampling)
        return RealSpaceLineProfiles(self(r), sampling=sampling)

    def show(self, **kwargs):
        return self.to_lineprofiles().show(**kwargs)


class AtomicWaveFunction:
    def __init__(self, radial_wavefunction, ml):
        self._radial_wavefunction = radial_wavefunction
        self._ml = ml

    def __call__(self, r):
        return self._radial_wavefunction(r)

    @property
    def bound(self):
        return self._radial_wavefunction.bound

    @property
    def energy(self):
        return self._radial_wavefunction.energy

    @property
    def radial_grid(self):
        return self._radial_wavefunction.radial_grid

    @property
    def n(self):
        return self._radial_wavefunction.n

    @property
    def l(self):
        return self._radial_wavefunction.l

    @property
    def ml(self):
        return self._ml

    @property
    def quantum_numbers(self):
        return self.n, self.l, self.ml


@jit(nopython=True)
def numerov(f, x0, dx, dh):
    """Given precomputed function f(x), solves for x(t), which satisfies:
    x''(t) = f(t) x(t)
    """
    # f.copy() rather than np.zeros(len(f)): some numba/numpy pairings
    # (observed: numba 0.64.0 + numpy 2.4.3) fail to type numba's internal
    # np.zeros -> np.empty lowering inside @njit, while ndarray.copy() is
    # unaffected. Every element of x is overwritten below before being
    # read, so the borrowed initial values from f are never used.
    x = f.copy()
    x[0] = x0
    x[1] = x0 + dh * dx
    h2 = dh**2
    h12 = h2 / 12.0
    w0 = x0 * (1 - h12 * f[0])
    w1 = x[1] * (1 - h12 * f[1])
    xi = x[1]
    fi = f[1]
    for i in range(2, f.size):
        w2 = 2 * w1 - w0 + h2 * fi * xi  # here fi=f1
        fi = f[i]  # fi=f2
        xi = w2 / (1 - h12 * fi)
        x[i] = xi
        w0 = w1
        w1 = w2
    return x


def calculate_bound_radial_wavefunction(Z, n, l, xc="PBE"):
    from gpaw.atom.all_electron import AllElectron

    check_valid_quantum_number(Z, n, l)
    config_tuples = config_str_to_config_tuples(
        electron_configurations[chemical_symbols[Z]]
    )
    subshell_index = [shell[:2] for shell in config_tuples].index((n, l))

    with AllElectron(chemical_symbols[Z], xcname=xc, txt=None) as ae:
        ae.run()

    energy = ae.e_j[subshell_index] * units.Hartree

    return RadialWavefunction(
        n=n,
        l=l,
        energy=energy,
        radial_grid=ae.r,
        radial_values=ae.u_j[subshell_index],
    )


def radial_schroedinger_equation(ef, l, r, vr):
    return l * (l + 1) / r**2 - vr(r) / r - ef


# Radial step of the continuum integration grid [Bohr], and the largest grid we
# are willing to build before giving up on resolving the asymptotic region.
_CONTINUUM_STEP = 20.0 / (1000000 - 1)
_CONTINUUM_MAX_RADIUS = 150.0

# The outer region must span this many oscillations, and the centrifugal term
# throughout it must be this small a fraction of the kinetic energy, for the
# wave to be free-particle-like enough to read off its amplitude. The envelope
# of a free wave is exactly constant, so one oscillation is enough to sample it;
# the spread of the envelope is checked separately as a diagnostic.
_CONTINUUM_PERIODS = 1.0
_CONTINUUM_CENTRIFUGAL_TOLERANCE = 0.02

# Fraction of the grid, measured from the outer edge, used to read the amplitude.
_ASYMPTOTIC_REGION_FRACTION = 0.25

# A cell smaller than this many delocalisation lengths truncates the transition
# potential enough to matter; calibrated on the carbon K edge, which converges by
# about four.
_DELOCALISATION_MARGIN = 4.0

# generate_scattered_waves pads each site chunk up to a multiple of this before
# scattering, so the ifft2 batch shape depends on the bucket rather than on
# the data-dependent surviving-site count. 8 measured at ~10 % average
# padding slack with 32 distinct shapes for a 256-site max_batch, comfortably
# inside the cuFFT plan cache #378 sized to 64 entries; a smaller multiple
# pads less but lets more distinct shapes through, a larger one the reverse.
# That 10 % figure only holds once a chunk is comfortably above the bucket
# size -- see generate_scattered_waves's site_ceiling, which caps how far a
# small, memory-budget-limited chunk is allowed to pad.
_SCATTER_BATCH_BUCKET = 8

# Sentinel axis length used to probe validate_chunks for the real per-chunk
# site ceiling max_batch/the VRAM budget allows, far larger than any
# max_elements-derived chunk size on any real device -- 2**24 sites is
# already a multi-hundred-GB chunk at any real gpts/dtype. The probe's cost
# does not scale with this constant the way it first looked like it did (a
# quarter-million-entry chunk tuple at a 10**9 sentinel was not the
# bottleneck -- shrinking it to 2**24's ~1000-entry tuple barely moved the
# measured cost), so this is sized for correctness margin, not performance;
# see _get_site_ceiling for how the actual per-call cost is avoided
# (memoization, not sentinel tuning).
_SCATTER_BATCH_CEILING_PROBE_SITES = 2**24


def _continuum_radial_grid(ef: float, lprime: int) -> np.ndarray:
    """
    Radial grid whose outer quarter is asymptotically free.

    The amplitude of the continuum wave can only be read off where the
    centrifugal barrier is negligible and the wave has completed several
    oscillations. Both conditions are hardest to satisfy at low continuum
    energy and high angular momentum, so the grid is extended as needed.

    Parameters
    ----------
    ef : float
        Continuum energy [Rydberg].
    lprime : int
        Angular momentum of the continuum state.

    Returns
    -------
    r : np.ndarray
        Radial grid [Bohr].
    """
    k = np.sqrt(ef)

    fraction = _ASYMPTOTIC_REGION_FRACTION

    # The outer region spans `fraction` of the grid and must contain enough
    # oscillations to sample the envelope.
    radius = max(20.0, _CONTINUUM_PERIODS * 2 * np.pi / (k * fraction))

    if lprime > 0:
        # The centrifugal term is largest at the inner edge of the outer region.
        free_radius = np.sqrt(
            lprime * (lprime + 1) / (_CONTINUUM_CENTRIFUGAL_TOLERANCE * ef)
        )
        radius = max(radius, free_radius / (1.0 - fraction))

    if radius > _CONTINUUM_MAX_RADIUS:
        warnings.warn(
            f"the continuum state (epsilon={ef * units.Rydberg:.3g} eV, "
            f"l'={lprime}) does not reach its asymptotic form within "
            f"{_CONTINUUM_MAX_RADIUS} Bohr; its normalisation, and hence the "
            "absolute scale of the transition potential, may be inaccurate",
            RuntimeWarning,
            stacklevel=3,
        )
        radius = _CONTINUUM_MAX_RADIUS

    return np.linspace(1e-12, radius, int(round(radius / _CONTINUUM_STEP)) + 1)


def _asymptotic_amplitude(r: np.ndarray, u: np.ndarray, k: float) -> float:
    """
    Amplitude of the asymptotic oscillation ``u(r) -> A sin(k r + delta)``.

    Taken from the envelope ``sqrt(u^2 + (u'/k)^2)`` over the outer region,
    which is constant wherever the wave is free.

    Using ``max(u)`` instead, as earlier versions of abTEM did, is wrong in two
    regimes: at low continuum energy the grid spans less than one oscillation,
    and for ``l' >= 2`` the envelope overshoots its asymptotic value near the
    turning point of the centrifugal barrier, so the maximum is attained well
    inside the atom.

    Parameters
    ----------
    r : np.ndarray
        Radial grid [Bohr].
    u : np.ndarray
        Radial wavefunction on that grid.
    k : float
        Asymptotic wavenumber [1/Bohr].

    Returns
    -------
    amplitude : float
    """
    outer = r > (1.0 - _ASYMPTOTIC_REGION_FRACTION) * r[-1]

    du = np.gradient(u, r)
    envelope = np.sqrt(u[outer] ** 2 + (du[outer] / k) ** 2)

    mean = float(np.mean(envelope))
    if mean <= 0.0:
        raise RuntimeError(
            "the continuum wavefunction vanishes in the asymptotic region"
        )

    spread = float(np.std(envelope)) / mean
    if spread > 0.05:
        warnings.warn(
            f"the continuum wavefunction amplitude varies by {spread:.1%} over "
            "the asymptotic region, so it has not reached its free-particle "
            "form; its normalisation may be inaccurate",
            RuntimeWarning,
            stacklevel=3,
        )

    return float(np.median(envelope))


# GPAW's xc kernels clamp the density from below at this value (measured: an
# LDA/PBE atom's vxc is exactly constant wherever n < 1e-10).
_GPAW_XC_DENSITY_FLOOR = 1e-10


@lru_cache(maxsize=8)
def _atomic_rv(Z, xc="PBE"):
    """r*V(r) of the neutral ground-state atom [Rydberg * Bohr], from a scalar-
    relativistic GPAW all-electron calculation. The potential the continuum
    states are solved in.

    GPAW evaluates the xc potential at a floored density, so in the vacuum
    beyond ~17 Bohr (LDA) / ~27 Bohr (PBE) its vxc sits at a constant
    -8.5e-4 Hartree instead of vanishing -- the same for every element, and
    however far the radial grid extends. That constant made r*V grow
    linearly to the edge of the grid and, extrapolated beyond it, shifted
    the continuum's asymptotic wavenumber (q/k = 1.012 at 1 eV). Below the
    floor vxc is scaled as n^(1/3), the low-density limit of LDA exchange and
    correlation, which is continuous at the floor and vanishes in vacuum; r*V
    of the neutral atom then goes to ~0 by the edge of the grid and is held
    constant beyond it.

    Cached because it depends on neither the continuum energy nor the angular
    momentum, while an energy-integrated transition potential asks for many of
    both.
    """
    from gpaw.atom.aeatom import AllElectronAtom

    ae = AllElectronAtom(chemical_symbols[Z], xc=xc, log=io.StringIO())
    ae.run()
    ae.scalar_relativistic = True
    ae.refine()

    r = ae.rgd.r_g
    n = ae.n_sg.sum(0)
    vr = ae.vr_sg[0].copy()  # r * (vxc + vH) - Z [Hartree * Bohr]
    below_floor = n < _GPAW_XC_DENSITY_FLOOR
    vxc = ae.vxc_sg[0][below_floor]
    vr[below_floor] -= r[below_floor] * vxc * (
        1 - np.cbrt(n[below_floor] / _GPAW_XC_DENSITY_FLOOR)
    )

    # -2: to the sign and Rydberg units of radial_schroedinger_equation.
    rv = -2 * vr

    return interp1d(r, rv, fill_value=(rv[0], rv[-1]), bounds_error=False)


def calculate_continuum_radial_wavefunction(Z, n, l, lprime, epsilon, xc="PBE"):
    check_valid_quantum_number(Z, n, l)

    vr = _atomic_rv(Z, xc=xc)

    ef = epsilon / units.Rydberg

    r = _continuum_radial_grid(ef, lprime)
    f = radial_schroedinger_equation(ef, lprime, r, vr)

    ur = numerov(f, 0.0, 1e-12, r[1] - r[0])

    # Energy normalisation, <eps|eps'> = delta(eps - eps') with eps in Rydberg:
    # u(r) -> sin(k r + delta) / sqrt(pi k), so the asymptotic amplitude is
    # 1 / sqrt(pi k) with k = sqrt(ef).
    ur = ur / _asymptotic_amplitude(r, ur, k=np.sqrt(ef))
    ur = ur / (np.sqrt(np.pi) * ef ** (1 / 4))

    return RadialWavefunction(
        n=None,
        l=lprime,
        energy=epsilon,
        radial_grid=r,
        radial_values=ur,
    )


class BaseTransitionCollection:
    def __init__(self, Z):
        self._Z = Z

    @property
    def Z(self):
        return self._Z

    @abstractmethod
    def get_transition_potential(self):
        pass


class EnergyIntegral(CopyMixin):
    """
    Quadrature over the continuum energy of an ionisation edge.

    A transition potential built at a single continuum energy ``epsilon`` is
    differential in energy loss. Techniques that collect the whole edge, EDX
    above all, need it integrated over the continuum instead. This class
    supplies the sample energies and the weights that perform that integral.

    The integrand is close to flat just above threshold and then falls off as a
    slow power law, so the nodes are placed by Gauss-Legendre quadrature in
    ``log(epsilon)``, which handles both regimes with few points.

    Parameters
    ----------
    stop : float
        Upper limit of the integration [eV], measured from the ionisation
        threshold. The integrand decays slowly, so this should be several times
        the edge energy and must be convergence-tested; integrating only over a
        typical EELS window captures a small fraction of the total.
    start : float, optional
        Lower limit [eV], measured from threshold. Default is 1.0. The
        contribution of the neglected interval below it is small because the
        integrand is finite at threshold.
    num : int, optional
        Number of quadrature nodes. Default is 16.

    Examples
    --------
    >>> integral = EnergyIntegral(stop=4000.0, num=16)  # doctest: +SKIP
    >>> transitions = SubshellTransitions(14, 1, 0, epsilon=integral)  # doctest: +SKIP
    """

    def __init__(self, stop: float, start: float = 1.0, num: int = 16):
        stop = float(stop)
        start = float(start)
        num = int(num)

        if not 0.0 < start < stop:
            raise ValueError(
                f"require 0 < start < stop, got start={start}, stop={stop}"
            )
        if num < 1:
            raise ValueError(f"'num' must be at least 1, got {num}")

        self._start = start
        self._stop = stop
        self._num = num

    @property
    def start(self) -> float:
        """Lower integration limit above threshold [eV]."""
        return self._start

    @property
    def stop(self) -> float:
        """Upper integration limit above threshold [eV]."""
        return self._stop

    @property
    def num(self) -> int:
        """Number of quadrature nodes."""
        return self._num

    def __len__(self) -> int:
        return self._num

    @property
    def _nodes_and_weights(self) -> tuple[np.ndarray, np.ndarray]:
        nodes, weights = np.polynomial.legendre.leggauss(self._num)

        a, b = np.log(self._start), np.log(self._stop)
        log_energies = 0.5 * (b - a) * nodes + 0.5 * (a + b)
        energies = np.exp(log_energies)

        # Change of variable: integral f d(eps) = integral f eps d(log eps).
        return energies, weights * 0.5 * (b - a) * energies

    @property
    def energies(self) -> np.ndarray:
        """Continuum energies at which the transition potential is evaluated [eV]."""
        return self._nodes_and_weights[0]

    @property
    def weights(self) -> np.ndarray:
        """Quadrature weights [eV], such that ``sum(weights * f(energies))`` is the integral."""
        return self._nodes_and_weights[1]


class SubshellTransitions(BaseTransitionCollection):
    def __init__(
        self,
        Z: int,
        n: int,
        l: int,
        order: int = 1,
        min_contrast: float = 1.0,
        epsilon: float | EnergyIntegral = 1.0,
        xc: str = "PBE",
    ):
        check_valid_quantum_number(Z, n, l)
        self._n = n
        self._l = l
        self._order = order
        self._min_contrast = min_contrast
        self._epsilon = epsilon
        self._xc = xc
        super().__init__(Z)

    def __len__(self):
        return len(self.get_transition_quantum_numbers())

    @property
    def bound_configuration(self):
        return electron_configurations[chemical_symbols[self.Z]]

    @property
    def excited_configuration(self):
        return remove_electron_from_config_str(
            electron_configurations[chemical_symbols[self.Z]], self.n, self.l
        )

    @property
    def order(self):
        return self._order

    @property
    def min_contrast(self):
        return self._min_contrast

    @property
    def epsilon(self):
        return self._epsilon

    @property
    def xc(self):
        return self._xc

    @property
    def n(self):
        return self._n

    @property
    def l(self):
        return self._l

    @property
    def lprimes(self):
        min_new_l = max(self.l - self.order, 0)
        return range(min_new_l, self.l + self.order + 1)

    def get_bound_wave_function(self):
        wave_functions = calculate_bound_radial_wavefunction(
            Z=self.Z, n=self.n, l=self.l, xc=self.xc
        )
        return wave_functions

    @property
    def continuum_energies(self) -> np.ndarray:
        """Continuum energies at which the transition potential is evaluated [eV]."""
        if isinstance(self._epsilon, EnergyIntegral):
            return self._epsilon.energies
        return np.array([float(self._epsilon)])

    @property
    def continuum_weights(self) -> np.ndarray:
        """
        Quadrature weight of each continuum energy [eV].

        All ones for a single energy, in which case the transition potential
        stays differential in energy loss.
        """
        if isinstance(self._epsilon, EnergyIntegral):
            return self._epsilon.weights
        return np.ones(1)

    @property
    def energy_integrated(self) -> bool:
        """The transition potential is integrated over the continuum energy."""
        return isinstance(self._epsilon, EnergyIntegral)

    def get_excited_wave_functions(self):
        wave_functions = [
            calculate_continuum_radial_wavefunction(
                Z=self.Z, n=self.n, l=self.l, lprime=lprime, epsilon=epsilon
            )
            for lprime in self.lprimes
            for epsilon in self.continuum_energies
        ]
        return wave_functions

    def get_transition_weights(self) -> np.ndarray:
        """
        Quadrature weight of each transition, ordered as :meth:`get_transitions`.

        Different final states -- including different continuum energies -- are
        distinct and add incoherently, so these weights apply to the intensity.
        """
        excited_weights = np.concatenate(
            [
                np.repeat(self.continuum_weights, 2 * lprime + 1)
                for lprime in self.lprimes
            ]
        )
        return np.tile(excited_weights, 2 * self.l + 1)

    def get_transition_quantum_numbers(self):
        bound_states = [(self.n, self.l, ml) for ml in range(-self.l, self.l + 1)]

        excited_states = []
        for lprime in self.lprimes:
            for _ in self.continuum_energies:
                for mlprime in range(-lprime, lprime + 1):
                    excited_states.append((None, lprime, mlprime))

        transitions = []
        for bound_state, excited_state in itertools.product(
            bound_states, excited_states
        ):
            transitions.append((bound_state, excited_state))

        return transitions

    def get_transitions(self):
        bound_state = self.get_bound_wave_function()
        bound_states = [
            AtomicWaveFunction(bound_state, ml)
            for ml in range(-bound_state.l, bound_state.l + 1)
        ]

        excited_states = self.get_excited_wave_functions()
        excited_states = [
            AtomicWaveFunction(radial, ml)
            for radial in excited_states
            for ml in range(-radial.l, radial.l + 1)
        ]

        transitions = []
        for bound_state, excited_state in itertools.product(
            bound_states, excited_states
        ):
            transitions.append((bound_state, excited_state))

        return transitions

    def get_transition_potentials(
        self,
        extent: float | tuple[float, float] = None,
        gpts: float | tuple[int, int] = None,
        sampling: float | tuple[float, float] = None,
        energy: float = None,
        double_channel: bool = True,
    ):
        transitions = self.get_transitions()
        return TransitionPotential(
            self.Z,
            transitions,
            weights=self.get_transition_weights(),
            extent=extent,
            gpts=gpts,
            sampling=sampling,
            energy=energy,
            double_channel=double_channel,
        )


class BaseTransitionPotential(
    HasAcceleratorMixin, HasGrid2DMixin, CopyMixin, metaclass=ABCMeta
):
    def __init__(
        self,
        Z: int,
        extent: float | tuple[float, float],
        gpts: int | tuple[int, int],
        sampling: float | tuple[float, float],
        energy: float,
        double_channel: bool = True,
        **kwargs,
    ):
        self._Z = Z
        self._grid = Grid(extent=extent, gpts=gpts, sampling=sampling)
        self._accelerator = Accelerator(energy=energy)
        self._double_channel = double_channel
        super().__init__(**kwargs)

    def _task_local(self, match_to=None):
        """A private view of this transition potential for one task.

        A transition potential travels through the task graph as a single
        node (see ``shared_constant_arg``), so every task on a worker -- and
        every thread of the local scheduler -- is handed the *same* object.
        Matching its grid and accelerator to the wave functions mutates that
        shared state, which concurrent tasks would race on (an energy
        ensemble puts a different energy in each task). Work on a shallow
        copy with a private grid and accelerator instead, so nothing large
        is copied.

        Everything else stays shared, so this view alone is **not** enough
        to call the mutating methods on: ``scatter`` and
        ``generate_scattered_waves`` rebind ``_array`` and re-match the grid
        on ``self``. Both drivers rely on following this call with
        ``copy_to_device``, which rebuilds the object and privatizes that
        derived state; a caller that skips it must not mutate the result.
        The payload buffer itself is only ever read (the transforms
        allocate rather than overwrite their input). Note that
        ``copy.copy`` honours ``__getstate__`` by default, so a subclass
        that blanks an attribute there gets it blanked in this view as
        well -- except ``TransitionPotentialArray``, which defines its own
        ``__copy__`` that shares ``__dict__`` by reference instead (see that
        method).

        Parameters
        ----------
        match_to : Waves, optional
            Match the private grid and accelerator to these wave functions.
        """
        task_local = copy.copy(self)
        task_local._grid = self._grid.copy()
        task_local._accelerator = self._accelerator.copy()
        if match_to is not None:
            task_local.grid.match(match_to)
            task_local.accelerator.match(match_to)
        return task_local

    @property
    def double_channel(self) -> bool:
        return self._double_channel

    @property
    def Z(self) -> int:
        return self._Z

    @property
    @abstractmethod
    def metadata(self) -> dict:
        pass


class TransitionPotential(BaseTransitionPotential):
    def __init__(
        self,
        Z: int,
        transitions,
        weights=None,
        orbital_filling_factor: bool = True,
        extent: float | tuple[float, float] = None,
        gpts: int | tuple[int, int] = None,
        sampling: float | tuple[float, float] = None,
        energy: float = None,
        double_channel: bool = True,
    ):
        self._Z = Z
        self._orbital_filling_factor = orbital_filling_factor
        self._transitions = transitions

        if weights is None:
            weights = np.ones(len(transitions))
        else:
            weights = np.asarray(weights, dtype=float)
            if weights.shape != (len(transitions),):
                raise ValueError(
                    f"expected one weight per transition, got {weights.shape} "
                    f"for {len(transitions)} transitions"
                )
        self._weights = weights

        super().__init__(Z, extent, gpts, sampling, energy, double_channel)

    @property
    def weights(self) -> np.ndarray:
        """Quadrature weight of each transition [eV]."""
        return self._weights

    def __len__(self) -> int:
        return len(self._transitions)

    @property
    def orbital_filling_factor(self) -> bool:
        return self._orbital_filling_factor

    @property
    def double_channel(self) -> bool:
        return self._double_channel

    @property
    def Z(self) -> int:
        return self._Z

    @property
    def ensemble_shape(self) -> tuple[int]:
        return (len(self._transitions),)

    @property
    def ensemble_axes_metadata(self) -> list[AxisMetadata]:
        energies = [excited.energy for (_, excited) in self._transitions]
        resolved_in_energy = len(set(np.round(energies, 6))) > 1

        values = []
        for (bound, excited), energy in zip(
            self.transition_quantum_numbers, energies
        ):
            label = f"{bound[1:]} → {excited[1:]}"
            if resolved_in_energy:
                label = f"{label}, {energy:.3g} eV"
            values.append(label)

        label = "(l,ml)→(l',ml')"
        tex_label = r"$(\ell, m_l) → (\ell', m_l')$"
        if resolved_in_energy:
            label = f"{label}, epsilon"
            tex_label = r"$(\ell, m_l) → (\ell', m_l'), \epsilon$"

        return [
            OrdinalAxis(values=values, label=label, tex_label=tex_label)
        ]

    @property
    def metadata(self) -> dict:
        bound = self.transition_quantum_numbers[0][0]
        return {"Z": self.Z, "n": bound[0], "l": bound[1]}

    @property
    def transitions(self):
        return self._transitions

    @property
    def transition_quantum_numbers(self):
        return [
            (bound.quantum_numbers, excited.quantum_numbers)
            for (bound, excited) in self._transitions
        ]

    def _calculate_overlap_integral(self, lprimeprime, bound, excited, k):
        # np.arange stops short of its end by up to one step, so with only the 5 %
        # margin a coarse grid (max(k) * extent below ~20, e.g. 16 pixels) ended
        # below max(k) and interp1d refused the largest k. Reach at least one step
        # past max(k); grids that already did are unchanged.
        step = 1 / max(self.extent)
        k_max = np.max(k)
        radial_grid = np.arange(0, max(k_max * 1.05, k_max + step), step)
        integration_grid = np.linspace(0, bound.radial_grid[-1], 20000)

        values = (
            bound(integration_grid)
            * spherical_jn(
                lprimeprime,
                2 * np.pi * units.Bohr * radial_grid[:, None] * integration_grid[None],
            )
            * excited(integration_grid)
        )

        integral = np.trapezoid(values, integration_grid, axis=1) / (
            units.Bohr * np.sqrt(units.Rydberg)
        )

        return interp1d(radial_grid, integral)(k)

    def _calculate_form_factor(self, bound, excited, k, phi, theta):
        try:
            from sympy.physics.wigner import wigner_3j
        except ImportError as e:
            raise ImportError(
                "Calculating core-loss EELS form factors requires sympy. "
                "Install it with `pip install abtem[gpaw]` or "
                "`pip install sympy`."
            ) from e

        Hn0 = np.zeros_like(k, dtype=complex)
        l = bound.l
        lprime = excited.l
        ml = bound.ml
        mlprime = excited.ml

        mask = k <= np.max(k) * 2 / 3

        for lprimeprime in range(abs(l - lprime), abs(l + lprime) + 1):
            jq = self._calculate_overlap_integral(lprimeprime, bound, excited, k)

            for mlprimeprime in range(-lprimeprime, lprimeprime + 1):
                if ml - mlprime - mlprimeprime != 0:
                    continue

                lprime = int(lprime)
                lprimeprime = int(lprimeprime)
                l = int(l)
                mlprime = int(mlprime)
                mlprimeprime = int(mlprimeprime)
                ml = int(ml)

                prefactor = (
                    np.sqrt(4 * np.pi)
                    * ((-1j) ** lprimeprime)
                    * np.sqrt((2 * lprime + 1) * (2 * lprimeprime + 1) * (2 * l + 1))
                    * (-1.0) ** (mlprime + mlprimeprime)
                    * float(wigner_3j(lprime, lprimeprime, l, 0, 0, 0))
                    * float(
                        wigner_3j(lprime, lprimeprime, l, -mlprime, -mlprimeprime, ml)
                    )
                )

                if np.abs(prefactor) < 1e-12:
                    continue

                Ylm = sph_harm_y(lprimeprime, mlprimeprime, theta, phi)
                Hn0[mask] += prefactor * (jq * Ylm)[mask]

        return Hn0

    def integrated_intensities(self):
        intensities = self.build().to_images().intensity()
        return intensities.array.sum((-2, -1)) * np.prod(self.sampling)

    def filter_by_intensity(self, threshold: float) -> TransitionPotential:
        integrated_intensities = self.integrated_intensities()
        order = np.argsort(-integrated_intensities)
        integrated_intensities = integrated_intensities[order]

        cumulative = np.cumsum(integrated_intensities / integrated_intensities.sum())

        n = np.searchsorted(cumulative, threshold) + 1

        # Keep the n strongest transitions. Earlier versions sliced the
        # unsorted list instead, which kept an arbitrary subset; the sibling
        # TransitionPotentialArray.filter_by_intensity has always used `order`.
        included = order[:n]
        transitions = [self.transitions[i] for i in included]

        if not len(transitions) > 0:
            raise RuntimeError()

        kwargs = self._copy_kwargs(exclude=("transitions", "weights"))
        kwargs["transitions"] = transitions
        kwargs["weights"] = self._weights[included]

        return self.__class__(**kwargs)

    def build(self) -> TransitionPotentialArray:
        self.grid.check_is_defined()
        self.accelerator.check_is_defined()

        # The scattered electron must be left with positive energy. Without this
        # check an epsilon range reaching past the beam energy fails much deeper
        # down, in energy2wavelength, with no hint of the cause.
        losses = [
            excited.energy - bound.energy for (bound, excited) in self._transitions
        ]
        max_loss = max(losses)
        if max_loss >= self.energy:
            threshold = -min(bound.energy for (bound, _) in self._transitions)
            raise ValueError(
                f"the largest energy loss ({max_loss:.0f} eV) exceeds the beam "
                f"energy ({self.energy:.0f} eV). The loss is the ionisation "
                f"threshold ({threshold:.0f} eV) plus the continuum energy, so "
                "reduce 'stop' of the EnergyIntegral, or raise the beam energy"
            )

        # An inelastic event has a delocalisation length b ~ hbar v / dE, and a
        # cell smaller than a few b truncates the transition potential. The error
        # grows with beam energy, so an unconverged cell biases not just the
        # magnitude but its energy dependence: a carbon K edge in an 8 A cell is
        # 6 % high at 60 keV and 41 % high at 300 keV.
        min_loss = min(losses)
        gamma = 1 + self.energy / 510998.95
        beta = np.sqrt(1 - 1 / gamma**2)
        delocalisation = 1973.27 * beta / min_loss  # [A]
        if min(self.extent) < _DELOCALISATION_MARGIN * delocalisation:
            warnings.warn(
                f"the cell ({min(self.extent):.1f} A) is small compared with the "
                f"inelastic delocalisation ({delocalisation:.1f} A at "
                f"{min_loss:.0f} eV loss); the transition potential is truncated "
                "and the cross-section overestimated. Increase the extent until "
                "the result converges",
                RuntimeWarning,
                stacklevel=2,
            )

        array = np.zeros(
            (len(self._transitions),) + self.gpts, dtype=get_dtype(complex=True)
        )
        k0 = 1 / energy2wavelength(self.energy)

        for i, (bound, excited) in enumerate(self._transitions):
            energy_loss = bound.energy - excited.energy

            kn = 1 / energy2wavelength(self.energy + energy_loss)

            kz = k0 - kn

            kxy, phi = polar_spatial_frequencies(self.gpts, self.sampling)
            k = np.sqrt(kxy**2 + kz**2)
            theta = np.pi - np.arctan(kxy / kz)

            array[i] = self._calculate_form_factor(bound, excited, k, phi, theta)

            if self._orbital_filling_factor:
                # 4*l+2 is the full subshell's electron count: spin (2) times
                # orbital degeneracy (2*l+1). The orbital part is already
                # realised explicitly -- SubshellTransitions.get_transitions
                # builds one bound state per ml and this array is summed
                # incoherently over all of them -- so only the spin factor
                # belongs here. Applying 4*l+2 per ml double-counts the
                # orbital degeneracy by (2*l+1); invisible for l=0, where
                # 4*l+2 reduces to the spin-only factor of 2.
                array[i] *= np.sqrt(2)

            array[i] *= relativistic_mass_correction(self.energy) / (
                2 * np.pi**2 * kn * k**2 * energy2sigma(self.energy)
            )

            # The continuum states are energy-normalised in Rydberg, but
            # _calculate_overlap_integral already divides by sqrt(units.Rydberg)
            # to convert to a per-eV normalisation, so the form factor is
            # differential per eV and the weights, also in eV, apply directly.
            # Distinct final states add incoherently, so the weight belongs to
            # the intensity and enters the amplitude as its square root.
            array[i] *= np.sqrt(self._weights[i])

        # In place: `array / np.prod(...)` divides by a float64 numpy scalar,
        # which under NEP 50 promotes the whole array to complex128 and silently
        # discards the dtype the array was allocated with.
        array /= np.prod(self.sampling)

        return TransitionPotentialArray(
            self.Z,
            array,
            energy=self.energy,
            extent=self.extent,
            sampling=self.sampling,
            ensemble_axes_metadata=self.ensemble_axes_metadata,
            metadata=self.metadata,
        )

    def scatter(self, waves: Waves, sites: Atoms | Atom | np.ndarray) -> Waves:
        self.grid.match(waves)
        self.accelerator.match(waves)

        return self.build().scatter(waves, sites)

    def show(self, **kwargs):
        return self.build().to_images().show(**kwargs)


def fast_roll(array, shifts):
    """Batched 2D circular roll: ``out[i] == xp.roll(array, shifts[i], axis=(0, 1))``.

    On CPU the per-site quadrant-copy loop is already very fast — each slice is
    a memmove — and beats both ``xp.roll`` in a loop and a full advanced-indexing
    gather. On GPU the advanced-indexing form wins because the per-site loop
    serialises kernel launches; we dispatch on the backend.

    Shifts are first reduced modulo ``H`` / ``W`` so negative and out-of-range
    values are handled correctly (the previous version raised RuntimeError on
    negative shifts).
    """
    xp = get_array_module(array)
    H, W = array.shape[-2:]
    shifts = shifts.copy()
    shifts[:, 0] %= H
    shifts[:, 1] %= W

    if xp is not np:
        # GPU path: batched gather. CuPy's advanced indexing launches one
        # kernel for the whole batch instead of one per site.
        rows = (xp.arange(H)[None, :] - shifts[:, 0:1]) % H
        cols = (xp.arange(W)[None, :] - shifts[:, 1:2]) % W
        return array[rows[:, :, None], cols[:, None, :]]

    # CPU path: per-site quadrant copy. Memmove inside each branch is faster
    # than any vectorised numpy alternative we benchmarked.
    output = xp.empty((len(shifts),) + array.shape, dtype=array.dtype)
    for i in range(len(shifts)):
        s0, s1 = int(shifts[i, 0]), int(shifts[i, 1])
        if s0 > 0 and s1 > 0:
            output[i, :s0, :s1] = array[-s0:, -s1:]
            output[i, :s0, s1:] = array[-s0:, :-s1]
            output[i, s0:, :s1] = array[:-s0, -s1:]
            output[i, s0:, s1:] = array[:-s0, :-s1]
        elif s1 > 0:
            output[i, :, :s1] = array[:, -s1:]
            output[i, :, s1:] = array[:, :-s1]
        elif s0 > 0:
            output[i, :s0, :] = array[-s0:, :]
            output[i, s0:, :] = array[:-s0, :]
        else:
            output[i] = array

    return output


class TransitionPotentialArray(ArrayObject, BaseTransitionPotential):
    _base_dims = 2

    # _local_potential_device_cache and _device_array_cache are derived state:
    # populated lazily from the array already compared and the requesting
    # device. __getstate__ already drops both for pickling, for the same reason
    # -- they are a per-process convenience, not part of the object's
    # identity. Same pattern as Potential._sliced_atoms in
    # abtem/potentials/iam.py. _site_ceiling_cache is the same kind of
    # derived state, but its values are small ints, not device-resident
    # arrays -- safe to pickle, so __getstate__ does not reset it (see
    # _get_site_ceiling).
    _eq_exclude = (
        "_local_potential_device_cache",
        "_device_array_cache",
        "_site_ceiling_cache",
    )

    def __init__(
        self,
        Z: int,
        array: np.ndarray,
        energy: float = None,
        extent: float | tuple[float, float] = None,
        sampling: float | tuple[float, float] = None,
        ensemble_axes_metadata: list[AxisMetadata] = None,
        metadata: dict = None,
    ):
        super().__init__(
            Z=Z,
            extent=extent,
            gpts=array.shape[-2:],
            sampling=sampling,
            energy=energy,
            array=array,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

        self._derive_from_array()
        # Memo for _get_site_ceiling, keyed by (max_batch, waves.shape,
        # dtype, device) -- see that method.
        self._site_ceiling_cache: dict = {}
        self._threshold = None

    def _derive_from_array(self):
        """Derive the state that depends on the array's content; `__init__` and
        `_replace_array` call it."""
        self._local_potential = self.local_potential(space="real").sum(0)
        self._local_potential_device_cache = None
        # Memo for copy_to_device, keyed by target device -- see that method.
        # Set here, on the object every _task_local view is shallow-copied
        # from, so copy.copy's shared dict reference is what makes every
        # per-task view see what any sibling view already uploaded.
        self._device_array_cache: dict = {}

    def _replace_array(self, array):
        super()._replace_array(array)
        self._derive_from_array()

    @classmethod
    def from_array_and_metadata(cls, array, axes_metadata, metadata):
        raise NotImplementedError

    def effective_ionization_potential(
        self,
        sites: Atoms | Atom | np.ndarray | None = None,
        max_batch: int = 16,
    ) -> np.ndarray:
        r"""
        The effective local ionisation potential :math:`\mu(r)`.

        Summed over every final state, so that the ionisation probability of a
        wave function is the single real-space integral

        .. math::
            P = \int |\psi(r)|^2 \mu(r) \, dr,

        with no angular restriction and no scattered waves to propagate. This
        is exact for a detector that collects all scattering angles, which is
        the case for X-ray emission: Parseval's theorem turns the sum over
        final states of :math:`\int |H_f \psi|^2` into
        :math:`\int |\psi|^2 \sum_f |H_f|^2`.

        Parameters
        ----------
        sites : Atoms or Atom or np.ndarray, optional
            Positions of the ionised atoms. If given, the potential is summed
            over them; if None (default) a single site at the origin is
            returned.

        Returns
        -------
        mu : np.ndarray
            Real-valued array on the simulation grid.

        max_batch : int, optional
            Maximum number of sites to shift at once. Default is 16.

        Notes
        -----
        Unlike the scattered-wave route this does not truncate the ionisation
        signal at the antialiasing cutoff, so it is the more accurate of the
        two for an angle-unrestricted measurement.

        The sites are applied to the transition potential *amplitudes* and the
        intensities are summed afterwards, exactly as :meth:`scatter` does.
        Shifting the summed intensity instead would be cheaper -- one
        convolution with the site structure factor -- but wrong: the intensity
        has twice the bandwidth of the amplitude, so a sub-pixel Fourier shift
        of it rings, and mu picks up negative values of several percent.
        """
        self.accelerator.check_is_defined()
        self.grid.check_is_defined()

        xp = get_array_module(self.array)

        # The interaction constant enters the scattered amplitude in `scatter`,
        # so it enters mu squared.
        prefactor = energy2sigma(self.energy) ** 2

        if sites is None:
            return abs2(ifft2(self.array)).sum(0) * prefactor

        sites = self.validate_sites(sites)

        mu = xp.zeros(self.gpts, dtype=get_dtype(complex=False))

        if len(sites) == 0:
            return mu

        sites = copy_to_device(sites, self.array)
        sites = sites / xp.asarray(self.sampling, dtype=sites.dtype)

        for start in range(0, len(sites), max_batch):
            batch = sites[start : start + max_batch]
            shift = fft_shift_kernel(batch, self.gpts)
            shifted = ifft2(self.array[None] * shift[:, None])
            mu += abs2(shifted).sum((0, 1)) * prefactor

        return mu

    def local_potential(self, max_angle=None, space="reciprocal"):
        """
        Parameters
        ----------
        max_angle : float
            Maximum scattering angle [mrad] for the local potential calculation.
        space : str, optional
            Specifies the coordinate space in which the potential is calculated.
            Default is "reciprocal". Possible values are "reciprocal" and "real".

        Returns
        -------
        array : ndarray
            The calculated local potential.

        """
        self.accelerator.check_is_defined()
        fourier_space_sampling = self.reciprocal_space_sampling

        angular_sampling = (
            fourier_space_sampling[0] * self.wavelength * 1e3,
            fourier_space_sampling[1] * self.wavelength * 1e3,
        )

        array = self.array

        if max_angle is not None:
            region = _polar_detector_bins(
                gpts=self.gpts,
                sampling=angular_sampling,
                inner=0.0,
                outer=max_angle,
                nbins_radial=1,
                nbins_azimuthal=1,
                fftshift=False,
                rotation=0.0,
                # offset=self.offset,
                return_indices=False,
            )
            region = region >= 0.0
            array = array * region

        if space == "reciprocal":
            array = abs2(array)
        elif space == "real":
            array = abs2(ifft2(array))
        else:
            raise ValueError(
                "The 'space' parameter is invalid. Accepted values are 'reciprocal' or"
                " 'real'."
            )

        return array

    def integrated_intensities(self, max_angle: float, space: str = "reciprocal"):
        array = self.local_potential(max_angle, space)
        intensity = array.sum((-2, -1)) * np.prod(self.sampling)
        return intensity

    def filter_by_intensity(
        self, threshold: float, max_angle: float
    ) -> TransitionPotential:
        intensities = self.integrated_intensities(max_angle)
        order = np.argsort(-intensities)
        intensities = intensities[order]
        cumulative = np.cumsum(intensities / intensities.sum())
        n = np.searchsorted(cumulative, threshold) + 1
        included = order[:n]
        return self[included]

    def absolute_threshold(self, waves: Waves, threshold: float = 1.0):
        """The overlap cut that ``filter_sites`` applies for a relative
        ``threshold``: ranking the overlap of a site placed at every pixel
        with ``waves``, the most-overlapping pixels that together carry the
        fraction ``threshold`` of the total overlap all lie above the cut.
        Evaluate it on the waves that the sites are then filtered against
        -- applied to a different (e.g. further propagated) wave, a group of
        symmetry-tied sites at the cut falls below it all at once.

        Returns 0.0, which disables filtering, for ``threshold >= 1``.
        """
        if threshold >= 1.0:
            return 0.0

        if hasattr(waves, "build"):
            waves = waves.build(lazy=False)
        # The whole intensity is reduced to one host-side number: lazy waves are
        # computed once, into a copy, rather than piecewise by the operations below
        waves = waves.ensure_computed(progress_bar=False).ensure_real_space()

        array = abs2(waves.array)

        # This runs once per scattering slice; reuse the local potential
        # derived from the array (_derive_from_array) and its cached device
        # copy instead of re-deriving and re-uploading both on every call.
        local_potential = self._local_potential_on_device(array)

        complex_dtype = get_dtype(complex=True)
        overlap = fft2_convolve(
            local_potential[(None,) * (len(array.shape) - 2)].astype(complex_dtype),
            fft2(array.astype(complex_dtype)),
        ).real

        # Rank on a CUDA device, where only the cut itself then comes back to
        # the host; any other backend (e.g. torch/MPS, whose NumPy layer this
        # sort/reverse/searchsorted chain is not verified on) ranks on the host.
        if cp is None or get_array_module(overlap) is not cp:
            overlap = copy_to_device(overlap, "cpu")
        xp = get_array_module(overlap)
        overlap = xp.sort(overlap.ravel())[::-1]

        cumulative = xp.cumsum(overlap)
        cumulative /= cumulative[-1]

        # The pixels ranked 0..index together carry at least the fraction
        # ``threshold`` of the overlap, so the cut is the overlap of pixel
        # ``index`` itself -- not of pixel ``index - 1``, which stopped the
        # retained set short of the requested fraction (and, for a threshold
        # below the largest single-pixel fraction, wrapped to -1, i.e. the
        # *smallest* overlap, keeping almost every site).
        index = min(
            int(
                xp.searchsorted(
                    cumulative,
                    xp.asarray(threshold),
                    side="left",
                )
            ),
            len(overlap) - 1,
        )

        # filter_sites keeps sites whose overlap is strictly greater than the
        # returned value, recomputing it by direct summation, which differs
        # from this FFT convolution by float round-off (~1 ulp of the largest
        # overlap). Lower the cut by a few such ulps so that the pixel at the
        # cut -- and any group of (symmetry-)tied pixels with it -- is kept
        # whole rather than partly lost to round-off.
        tolerance = 8 * np.finfo(overlap.dtype).eps * float(overlap[0])
        return max(float(overlap[index]) - tolerance, 0.0)

    def validate_sites(self, sites: Atoms | Atom) -> np.ndarray:
        if isinstance(sites, Atoms):
            sites = sites[sites.numbers == self.Z].positions[:, :2]
        elif isinstance(sites, Atom):
            if sites.number == self.Z:
                sites = sites.position[:2]
            else:
                sites = np.zeros((0, 2), dtype=get_dtype())
        else:
            sites = np.array(sites)

        if len(sites.shape) == 1:
            sites = sites[None]

        sites = np.array(sites, dtype=get_dtype())
        return sites

    def _local_potential_on_device(self, like):
        """The local potential, resident on the device of ``like``.

        Cached per device so repeated calls reuse the upload; the cache is
        dropped when the local potential itself is recomputed.
        """
        xp = get_array_module(like)
        if xp is np:
            device = "cpu"
        elif backend.tp is not None and xp is backend.tp:
            # Metal exposes a single device, so its identity needs no index --
            # and a torch device carries neither an `id` nor a context to enter.
            device = "mps"
        else:
            # One process can drive several GPUs (outside the dask-cuda
            # process-per-GPU layout); an array cached for one device must
            # not be handed to a kernel running on another. Key on the device
            # ``like`` actually lives on -- a plain attribute read, so there
            # is no failure mode to fall back from -- rather than the
            # current-device context, which can differ from it.
            device = ("gpu", int(like.device.id))
        cache = getattr(self, "_local_potential_device_cache", None)
        if cache is not None and cache[0] == device:
            return cache[1]

        if xp is np or device == "mps":
            on_device = copy_to_device(self._local_potential, like)
        else:
            # Allocate on like's device, whatever device is current.
            with like.device:
                on_device = copy_to_device(self._local_potential, like)
        self._local_potential_device_cache = (device, on_device)
        return on_device

    def copy_to_device(self, device: str) -> Self:
        """Copy to a device, memoized per (shared graph node, device).

        ``ArrayObject.copy_to_device`` always rebuilds through ``__init__``,
        which recomputes ``_local_potential`` from the array -- an ``ifft2``
        + ``abs2`` + sum over the whole payload -- even when the array is
        already on the target device, since the free ``copy_to_device`` being
        a no-op there is invisible to ``__init__``. Once this object arrives
        as one graph node shared by every task on a worker (see
        ``BaseTransitionPotential._task_local``), both that recomputation and,
        on GPU, the host-to-device upload beneath it happen once per task
        rather than once per worker.

        This does NOT memoize the returned *object* -- ``scatter`` and
        ``generate_scattered_waves`` mutate what they are handed
        (``self._array = ...``, ``self.grid.match(...)``), so two tasks
        sharing one returned instance would race on those mutations exactly
        as ``_task_local`` exists to prevent one step earlier. What is safe
        to share is the immutable-in-practice *array data*: the device-
        resident array and the local potential derived from it are cached,
        and a fresh, independently-mutable wrapper is copied out each call.

        The cache lives in ``_device_array_cache``, set by
        ``_derive_from_array`` (``__init__`` and ``_replace_array``) on
        the object every ``_task_local`` view is shallow-copied from --
        ``copy.copy`` shares dict *references*, not contents, so every
        per-task view sees the same dict and therefore whatever a sibling
        view already uploaded, with its lifetime tied to the shared node.
        """
        key = _device_cache_key(device)
        cached = self._device_array_cache.get(key)

        if cached is None:
            array_on_device = copy_to_device(self.array, device)
            if array_on_device is self.array:
                local_potential_on_device = self._local_potential
            else:
                # Only a cupy array's .device is the context manager that
                # pins the upload to the right card. A torch tensor has a
                # .device too, but entering it would change torch's default
                # device for the block rather than pin anything.
                if cp is not None and get_array_module(array_on_device) is cp:
                    with array_on_device.device:
                        local_potential_on_device = copy_to_device(
                            self._local_potential, array_on_device
                        )
                else:
                    local_potential_on_device = copy_to_device(
                        self._local_potential, array_on_device
                    )
            cached = (array_on_device, local_potential_on_device)
            self._device_array_cache[key] = cached

        array_on_device, local_potential_on_device = cached

        result = copy.copy(self)
        result._array = array_on_device
        result._local_potential = local_potential_on_device
        result._local_potential_device_cache = None
        return result

    def __copy__(self):
        # Without this, copy.copy(self) -- what _task_local uses to build a
        # per-task view -- goes through __reduce_ex__/__getstate__ instead of
        # a plain __dict__ share, since a class with __getstate__ but no
        # __copy__ uses the former for BOTH pickling and copy.copy. That
        # silently gave every _task_local view its own fresh
        # _device_array_cache (__getstate__ always resets it, correctly for
        # pickling), defeating the memo in copy_to_device: sibling per-task
        # views never saw what one another had already uploaded. A real
        # shallow copy -- sharing __dict__ values by reference, which is what
        # _task_local's own docstring already promises ("everything else
        # stays shared") -- fixes it for this cache and matches the intended
        # semantics generally.
        cls = self.__class__
        new = cls.__new__(cls)
        new.__dict__.update(self.__dict__)
        return new

    def __getstate__(self):
        # Both device caches are a per-process convenience and must not ride
        # through pickle: they may hold cupy arrays and would bloat every dask
        # task carrying this object (and break unpickling on CPU-only workers).
        state = self.__dict__.copy()
        state["_local_potential_device_cache"] = None
        state["_device_array_cache"] = {}
        return state

    def filter_sites(self, waves, sites, threshold):
        """The sites at which the transition potential overlaps the waves.

        Parameters
        ----------
        waves : Waves or Probe
            The waves that are scattered.
        sites : Atoms, Atom or numpy.ndarray
            The candidate sites, as atoms or as an (n, 2) array of positions.
        threshold : float, optional
            The absolute overlap threshold; sites with an overlap above it are kept.
            Without a threshold all sites are kept.

        Returns
        -------
        Atoms or numpy.ndarray
            The sites that are kept, in the form they were given: the atoms of the
            transition potential's element for `Atoms`, positions otherwise. Without
            a threshold nothing is filtered and an `Atoms` or `Atom` is returned as
            it is; with a threshold a single `Atom` gives an array of positions.
        """
        if hasattr(waves, "build"):
            waves = waves.build(lazy=False)
        # As in absolute_threshold: the mask below needs the intensity in memory
        waves = waves.ensure_computed(progress_bar=False).ensure_real_space()

        # The mask below is computed over the validated array, which subsets an
        # Atoms input to this element: apply it to that subset, not to the whole
        # of the caller's atoms, or the two lengths disagree.
        original_sites = sites
        validated_sites = self.validate_sites(sites)
        kept = validated_sites

        if threshold is not None and threshold > 0.0:
            xp = get_array_module(waves.array)
            validated_sites = copy_to_device(validated_sites, waves.array)

            rounded_sites = xp.round(
                (validated_sites / xp.array(self.sampling))
            ).astype(int)

            # filter_sites runs once per site chunk, so re-uploading the
            # local potential here costs a full-grid host-to-device transfer
            # hundreds of times per task. Keep the device copy on the object,
            # as scatter() already does for the transition potentials.
            local_potential = self._local_potential_on_device(waves.array)

            # Stream the overlap reduction over sites in chunks. The full
            # (n_sites, *waves_shape, H, W) tensor that the naive computation
            # would build can dwarf available memory for big scans / many sites;
            # by reducing each chunk to a per-site sum before moving on, peak
            # transient is O(chunk_size) instead of O(n_sites).
            #
            # The chunk size targets the same byte budget as the rest of abTEM
            # (dask.chunk-size / dask.chunk-size-gpu) via validate_chunks, so
            # users who already tuned that knob for a memory-constrained
            # workstation get the tighter behaviour here automatically.
            abs2_waves = abs2(waves.array)
            n_sites = len(validated_sites)
            reduce_axes_offset = len(waves.shape) - 2  # broadcast dims per site

            chunks = validate_chunks(
                shape=(n_sites,) + waves.shape,
                chunks=("auto",) + (-1,) * len(waves.shape),
                max_elements="auto",
                dtype=waves.dtype,
                device=self.device,
            )[0]

            mask = xp.zeros(n_sites, dtype=bool)
            start = 0
            for chunk_size in chunks:
                end = start + chunk_size
                shifted = fast_roll(local_potential, rounded_sites[start:end])
                shifted = shifted.reshape(
                    (end - start,)
                    + (1,) * reduce_axes_offset
                    + shifted.shape[-2:]
                )
                overlaps = (shifted * abs2_waves[None]).sum(axis=(-2, -1))
                chunk_mask = overlaps > threshold
                if chunk_mask.ndim > 1:
                    chunk_mask = chunk_mask.any(
                        tuple(range(1, chunk_mask.ndim))
                    )
                mask[start:end] = chunk_mask
                start = end

            mask = copy_to_device(mask, "cpu")
            # if np.any(mask):
            #     print(shifted_local_potential.shape, waves.shape)
            #
            #     plt.imshow(
            #         shifted_local_potential[0, 0, 0]
            #         / shifted_local_potential[0, 0, 0].max()
            #         + abs2(waves.array).sum((0,1)) / abs2(waves.array[0, 0]).max()
            #     )
            #     plt.title("include")
            #     # plt.show()
            #     # plt.imshow(abs2(waves.array[0, 0]))
            #     plt.show()
            # else:
            #     plt.imshow(
            #         shifted_local_potential[0, 0, 0]
            #         / shifted_local_potential[0, 0, 0].max()
            #         + abs2(waves.array).sum((0,1)) / abs2(waves.array[0, 0]).max()
            #     )
            #     plt.title("skip")
            #     # plt.show()
            #     # plt.imshow(abs2(waves.array[0, 0]))
            #     plt.show()

            # print(type(mask), type(sites))

            kept = kept[mask]  # on the host: validated_sites was moved to the device
            if isinstance(original_sites, Atoms):
                return original_sites[original_sites.numbers == self.Z][mask]

            return kept

        # without a threshold nothing is filtered: the sites are returned as given
        if isinstance(original_sites, (Atoms, Atom)):
            return original_sites

        return kept

    def scatter(
        self, waves: Waves, sites: Atoms | Atom | np.ndarray, threshold: float = None
    ) -> Waves:
        """Scatter ``waves`` at ``sites``. Waves in reciprocal space are converted to
        real space, and the scattered waves are in real space."""
        waves = waves.ensure_real_space()
        self.grid.match(waves)
        self.accelerator.match(waves)
        self.grid.check_is_defined()
        self.accelerator.check_is_defined()
        xp = get_array_module(waves.array)

        sites = self.validate_sites(sites)
        sites = self.filter_sites(waves, sites, threshold=threshold)

        if len(sites) == 0:
            array = waves.array[None][[False]]

        else:
            self._array = copy_to_device(self.array, waves.array)
            sites = copy_to_device(sites, waves.array)

            sites = sites / xp.array(self.sampling, dtype=get_dtype())

            array = ifft2(
                self.array[None]
                * fft_shift_kernel(sites, self.gpts)[:, None]
                * energy2sigma(self.energy)
            )

            array = array.reshape(
                (
                    len(sites),
                    len(self),
                )
                + (1,) * (len(waves.shape) - 2)
                + array.shape[-2:]
            )

            array = array * waves.array[None, None]

            array = array.reshape((-1,) + array.shape[2:])

        d = waves._copy_kwargs(exclude=("array",))
        d["array"] = array

        # Carry the ionised edge onto the scattered waves, so that a detector
        # can tell which transition produced them. XrayDetector needs it to look
        # up the fluorescence yield.
        d["metadata"] = {**d.get("metadata", {}), **self.metadata}

        ensemble_axes_metadata = [AxisMetadata(label="sites")]

        d["ensemble_axes_metadata"] = (
            ensemble_axes_metadata + d["ensemble_axes_metadata"]
        )
        return waves.__class__(**d)

    def _get_site_ceiling(self, max_batch, waves: Waves, limit) -> int:
        """The real per-chunk site ceiling max_batch/the VRAM budget allows,
        independent of how many sites the calling generate_scattered_waves
        invocation happens to have -- see the padding block there for why
        this matters.

        Memoized on this object: generate_scattered_waves runs once per
        potential slice in the multislice driver against the same waves
        shape throughout one scan (see multislice.py's per-slice loop
        calling it on the same transition_potential), so recomputing this
        via validate_chunks on every call is pure waste. Measured inside a
        real driver loop -- not an isolated call to validate_chunks alone,
        which understated it -- the unmemoized probe cost ~3-6 ms/call
        against ~0.3 ms/call for an explicit int max_batch (which never
        probes at all, see below): a ~10x regression on the "auto" path
        that the sentinel-size tuning alone did not fix, since the cost
        scales with validate_chunks's internal handling of the sentinel
        axis length, not with the returned tuple's size.

        When max_batch is an explicit int, chunks[0] in the caller already
        *is* the ceiling -- validate_chunks tiles it verbatim regardless of
        max_elements -- so this returns immediately without touching the
        cache or calling validate_chunks again.
        """
        if isinstance(max_batch, numbers.Integral):
            return max_batch

        key = (max_batch, waves.shape, waves.dtype, self.device)
        cached = self._site_ceiling_cache.get(key)
        if cached is None:
            cached = max(
                validate_chunks(
                    shape=(_SCATTER_BATCH_CEILING_PROBE_SITES,) + waves.shape,
                    chunks=(max_batch,) + (-1,) * len(waves.shape),
                    max_elements=limit,
                    dtype=waves.dtype,
                    device=self.device,
                )[0]
            )
            self._site_ceiling_cache[key] = cached
        return cached

    def generate_scattered_waves(
        self,
        waves: Waves,
        sites: Atoms | Atom | np.ndarray,
        max_batch: int = "auto",
        threshold=None,
    ):
        """Yield ``(sites, scattered_waves)`` for chunks of ``sites``. Waves in
        reciprocal space are converted to real space once, and the scattered waves
        are in real space."""
        waves = waves.ensure_real_space()
        # Match before filtering: filter_sites reads self.sampling, and the
        # scatter path used to run this match first -- keep the immediate,
        # informative error for a grid mismatch.
        self.grid.match(waves)
        self.accelerator.match(waves)
        self.grid.check_is_defined()
        self.accelerator.check_is_defined()

        sites = self.validate_sites(sites)

        # Filter once for the whole set rather than inside every chunk.
        # filter_sites copies the mask back to the host, which synchronises
        # the device; doing that per chunk cost one synchronisation per chunk
        # -- for a production core-loss scan, ~1400 per task. The threshold is
        # applied per site and does not depend on how the sites are chunked,
        # so the surviving set is identical.
        if threshold is not None and threshold > 0.0:
            sites = self.filter_sites(waves, sites, threshold=threshold)
            if len(sites) == 0:
                return
            threshold = None

        if isinstance(max_batch, numbers.Integral):
            limit = int(max_batch * np.prod(waves.shape) * len(self))
        else:
            limit = max_batch

        chunks = validate_chunks(
            shape=(len(sites),) + waves.shape,
            chunks=(max_batch,) + (-1,) * len(waves.shape),
            max_elements=limit,
            dtype=waves.dtype,
            device=self.device,
        )[0]

        site_ceiling = self._get_site_ceiling(max_batch, waves, limit)

        start = 0
        for chunk in chunks:
            end = start + chunk
            if end - start == 0:
                break

            sites_chunk = sites[start:end]
            start = end

            # Pad the batch scatter() actually runs to a bucketed size, so
            # the ifft2 batch shape (n_padded * len(self)) depends on the
            # bucket rather than on the data-dependent surviving-site count.
            # Any real position works as padding -- sliced away below before
            # anything downstream sees it -- so the last site in the chunk is
            # repeated rather than fabricating a new one.
            #
            # Capped at site_ceiling: `chunk` was already sized by
            # validate_chunks against a VRAM target (max_elements=limit
            # above), and rounding it UP to a full bucket can multiply its
            # memory footprint by up to _SCATTER_BATCH_BUCKET -- exactly the
            # allocation the budget exists to bound, worst on memory-tight,
            # small-max_batch runs. site_ceiling >= n_real always (chunk
            # never exceeds it by construction), so the cap never truncates
            # real sites -- only how far padding is allowed to go.
            n_real = len(sites_chunk)
            n_padded = min(
                _ceil_to_multiple(n_real, _SCATTER_BATCH_BUCKET), site_ceiling
            )
            if n_padded > n_real:
                pad = np.repeat(sites_chunk[-1:], n_padded - n_real, axis=0)
                scatter_sites = np.concatenate([sites_chunk, pad], axis=0)
            else:
                scatter_sites = sites_chunk

            # threshold is None here: the sites were filtered above.
            scattered_waves = self.scatter(waves, scatter_sites, threshold=threshold)
            if n_padded > n_real:
                scattered_waves = scattered_waves[: n_real * len(self)]
            yield sites_chunk, scattered_waves

    def to_images(self):
        array = np.fft.fftshift(ifft2(self.array), axes=(-2, -1))
        return Images(
            array,
            sampling=self.sampling,
            ensemble_axes_metadata=self.ensemble_axes_metadata,
        )

    def show(self, **kwargs):
        return self.to_images().show(**kwargs)


def _extract_scattering_sites(potential, sites):
    """Extract scattering sites from a potential, or validate provided sites.

    Handles ``Potential`` and ``CrystalPotential`` (via ``get_sliced_atoms``;
    for a frozen-phonon ensemble these are the sites of its first member, see
    `_resolve_scattering_sites`) and ``FrozenPhonons``-wrapped potentials (via
    ``atoms``).
    """
    from abtem.slicing import SliceIndexedAtoms

    explicit = sites is not None
    if sites is None and hasattr(potential, "get_sliced_atoms"):
        sites = potential.get_sliced_atoms()
    elif sites is None and hasattr(potential, "atoms"):
        sites = potential.atoms

    if isinstance(sites, Atoms):
        # Follow the potential's own convention, so explicitly passed sites
        # are sliced exactly as sites=None would be.
        periodic = getattr(potential, "periodic", True)
        folds = getattr(potential, "_folds_atoms_far_outside_along_z", None)
        if explicit and folds is not None and folds():
            # Such a potential takes the atoms it is given more than
            # FACE_SLICE_WARNING_DISTANCE outside its cell along z as their
            # images in the cell, and slices them there; the atoms closer to a
            # face stay where they are and are clamped to the face slice below.
            # The potential's own atoms (sites=None) are folded already, so
            # only explicit sites are folded and warned about here, by the same
            # rule. Without it, a site at z = -5 Å in a 20 Å cell was ionised
            # in the entrance face slice, where the potential has the atom at
            # z = 15 Å.
            from abtem.potentials.iam import (
                _fold_far_outside_faces,
                _warn_if_given_atoms_far_outside_along_z,
            )

            # Explicit sites are in the potential's frame, along its z.
            _warn_if_given_atoms_far_outside_along_z([sites])
            sites = sites.copy()
            _fold_far_outside_faces(sites)

        sites = SliceIndexedAtoms(
            sites,
            slice_thickness=potential.slice_thickness,
            wrap=periodic,
        )
    elif not isinstance(sites, SliceIndexedAtoms):
        raise ValueError(
            "Could not derive scattering sites from the potential "
            f"({type(potential).__name__}). Pass ``sites=`` explicitly as an "
            "ase.Atoms or SliceIndexedAtoms covering the full simulation cell."
        )

    return sites


class _SitesPerConfiguration:
    """The scattering sites of each configuration of a potential ensemble.

    Holds an object array with the ensemble shape of the potential, one
    ``SliceIndexedAtoms`` per configuration. The core-loss multislice indexes
    it with the same ensemble index it runs that configuration's slices under,
    so each configuration ionises its own displaced atoms (abTEM issue #581).

    No ``__len__`` or ``__getitem__``, on purpose: numpy would then take an
    instance for a sequence when it is stored as one element of an object array.
    """

    def __init__(self, sites: np.ndarray):
        self._sites = sites

    @property
    def shape(self) -> tuple[int, ...]:
        return self._sites.shape

    def configuration(self, index: tuple[int, ...]):
        """The sites of the configuration at ensemble index ``index``."""
        return self._sites[index]

    def configurations(self) -> list:
        """The sites of every configuration."""
        return list(self._sites.flat)

    def _pair_with_potential_blocks(
        self, potential_args: tuple, chunks: tuple[tuple[int, ...], ...], lazy: bool
    ) -> tuple:
        """Attach to each block of a potential's partitioned argument the sites of
        the configurations in that block, as a ``(potential_block, sites)`` pair.

        The two cannot be passed as separate partitioned arguments: each
        partitioned argument of a transform gets its own output dimensions, so
        dask would pair every potential block with every block of sites rather
        than with its own.
        """
        from abtem.core.chunks import iterate_chunk_ranges
        from abtem.core.ensemble import _wrap_with_array
        from abtem.core.utils import itemset

        if len(potential_args) != 1:
            raise NotImplementedError(
                "per-configuration scattering sites need a potential that "
                "partitions into a single argument"
            )
        (potential_blocks,) = potential_args

        numblocks = tuple(len(c) for c in chunks)
        if tuple(potential_blocks.shape) != numblocks:
            raise RuntimeError(
                f"the potential partitions into blocks of shape "
                f"{tuple(potential_blocks.shape)}, its sites into {numblocks}"
            )

        site_blocks = np.empty(numblocks, dtype=object)
        for block_indices, chunk_range in iterate_chunk_ranges(chunks):
            itemset(
                site_blocks,
                block_indices,
                _SitesPerConfiguration(self._sites[chunk_range]),
            )

        if not lazy:
            paired = np.empty(numblocks, dtype=object)
            for index in np.ndindex(numblocks):
                itemset(paired, index, (potential_blocks[index], site_blocks[index]))
            return (paired,)

        import dask.array as da

        ndims = len(numblocks)

        # One graph node per block of sites, so a task receives the sites of
        # its own configurations only.
        def _nested(prefix):
            if len(prefix) == ndims:
                return da.from_delayed(
                    dask.delayed(_wrap_with_array)(site_blocks[prefix], ndims),
                    shape=(1,) * ndims,
                    dtype=object,
                )
            return [_nested(prefix + (i,)) for i in range(numblocks[len(prefix)])]

        lazy_site_blocks = da.block(_nested(()))

        def _pair(potential_block, sites_block):
            return _wrap_with_array((potential_block, sites_block.item()), ndims)

        index = tuple(range(ndims))
        paired = da.blockwise(
            _pair,
            index,
            potential_blocks,
            index,
            lazy_site_blocks,
            index,
            align_arrays=False,
            concatenate=True,
            dtype=object,
            meta=np.array((), dtype=object),
        )
        return (paired,)


def _sites_differ_per_configuration(potential) -> bool:
    """Whether each configuration of ``potential`` has sites of its own.

    True for an atom-based potential with more than one configuration, e.g.
    frozen phonons, whose ``get_sliced_atoms`` displaces the atoms of the
    first configuration only.

    A ``CrystalPotential`` ensemble qualifies when its unit is a pool of
    displaced configurations: every member draws its own mosaic of them, and
    its sites are the displaced atoms of that mosaic (abTEM issue #582, see
    ``CrystalPotential.get_sliced_atoms``). The members of a crystal whose unit
    has no frozen phonons all tile the same atoms, so their sites are resolved
    once.
    """
    from abtem.potentials.iam import CrystalPotential

    if isinstance(potential, CrystalPotential) and not potential._has_displaced_atoms:
        return False

    return (
        hasattr(potential, "get_sliced_atoms")
        and getattr(potential, "num_configurations", 1) > 1
    )


def _resolve_scattering_sites(potential, sites):
    """The scattering sites of ``potential``, per configuration where they differ.

    With ``sites=None`` and a potential whose configurations have sites of
    their own (see ``_sites_differ_per_configuration``), returns a
    ``_SitesPerConfiguration``, each configuration's sites taken from that
    ensemble member's own atoms, i.e. those its slices are built from.
    Resolved once for the whole ensemble, they were the first configuration's
    for every configuration (abTEM issue #581). Otherwise, and for sites that
    are already resolved, returns what ``_extract_scattering_sites`` does.
    """
    from abtem.core.utils import itemset

    if isinstance(sites, _SitesPerConfiguration):
        return sites

    if sites is not None or not _sites_differ_per_configuration(potential):
        return _extract_scattering_sites(potential, sites)

    per_configuration = np.empty(potential.ensemble_shape, dtype=object)
    for index, _, member in potential.generate_blocks(1):
        itemset(
            per_configuration, index, _extract_scattering_sites(member.item(), None)
        )

    return _SitesPerConfiguration(per_configuration)


def _prism_eels_detected_waves(s_matrix, scan, native=False):
    """The waves the PRISM-EELS reduction detects, one per position of ``scan``:
    the downsampled grid of ``s_matrix`` divided by its interpolation factor.
    With ``native``, the full downsampled grid instead: the double-channel
    beam-basis reduction detects there (see
    :func:`prism_transition_potential_scan_beam_basis`).
    They carry the probe metadata of the elastic dummy probes (semiangle cutoff
    and base tilt) and the antialias band limit of the built S-matrix, which the
    detectors of the results read. They only describe the grid; the array is a
    broadcast zero, so no memory is allocated for it."""
    from abtem.core.utils import safe_ceiling_int
    from abtem.waves import Waves

    xp = get_array_module(s_matrix.device)
    ds_gpts = s_matrix.downsampled_gpts
    interpolation = (1, 1) if native else s_matrix.interpolation
    gpts = tuple(safe_ceiling_int(n / f) for n, f in zip(ds_gpts, interpolation))
    extent = tuple(
        g * length / n for g, length, n in zip(gpts, s_matrix.extent, ds_gpts)
    )
    array = xp.broadcast_to(
        xp.zeros((), dtype=get_dtype(complex=True)), scan.shape + gpts
    )
    return Waves(
        array,
        energy=s_matrix.energy,
        extent=extent,
        ensemble_axes_metadata=scan.ensemble_axes_metadata,
        metadata=s_matrix.dummy_probes().metadata,
    )


def _prism_eels_common_setup(
    s_matrix, transition_potentials, scan, detectors, sites, s1_wave_vectors=None
):
    """Shared setup for the real-space and beam-basis PRISM-EELS drivers.

    ``ctx.s_waves`` holds the S1 plane waves of ``s1_wave_vectors`` (the BiP-PRISM
    parent beams), or of every beam of ``s_matrix`` if it is None. Only these
    columns are allocated: a full stack kept next to the parents would cancel
    the S1 memory saving of the partition.
    """
    import types as _types

    from abtem.antialias import AntialiasAperture
    from abtem.detectors import FlexibleAnnularDetector, validate_detectors
    from abtem.multislice import FreeSpacePropagator, conventional_multislice_step
    from abtem.prism.utils import plane_waves
    from abtem.scan import validate_scan
    from abtem.transfer import CTF
    from abtem.waves import Waves

    if isinstance(transition_potentials, (list, tuple)):
        if len(transition_potentials) != 1:
            raise NotImplementedError(
                "PRISM-EELS supports a single transition potential."
            )
        transition_potential = transition_potentials[0]
    else:
        transition_potential = transition_potentials

    potential = s_matrix.potential
    energy = s_matrix.energy
    extent = s_matrix.extent
    gpts = s_matrix.gpts
    xp = get_array_module(s_matrix.device)
    complex_dtype = get_dtype(complex=True)

    scan = validate_scan(scan)

    if detectors is None:
        detectors = [FlexibleAnnularDetector()]
    detectors = validate_detectors(detectors)

    wave_vectors = s_matrix.wave_vectors
    wave_vectors_np = np.array(
        wave_vectors.get() if hasattr(wave_vectors, "get") else wave_vectors
    )
    n_k = len(wave_vectors_np)

    s1_k = wave_vectors_np if s1_wave_vectors is None else s1_wave_vectors
    s_array = plane_waves(xp.asarray(s1_k, dtype=get_dtype()), extent, gpts)
    s_array = s_array * (
        float(np.prod(s_matrix.interpolation) / np.prod(s_array.shape[-2:]))
    )

    s_waves = Waves(
        s_array,
        energy=energy,
        extent=extent,
        ensemble_axes_metadata=[OrdinalAxis(values=tuple(range(len(s1_k))))],
    )

    antialias_aperture = AntialiasAperture()
    propagator = FreeSpacePropagator()

    transmissions = [
        antialias_aperture.bandlimit(
            s.transmission_function(energy=energy), in_place=False
        )
        for s in potential.generate_slices()
    ]

    # Arrives as one graph node shared by every task on this worker, so
    # match on a private view rather than mutating it. See _task_local.
    # Match BEFORE building: build() evaluates the form factors on self.gpts,
    # so an unbuilt TransitionPotential needs the grid first. This is the
    # order transition_potential_multislice_and_detect and
    # TransitionPotential.scatter already use.
    # An ALREADY-BUILT transition potential cannot be matched: its array has a
    # fixed shape, and _task_local below would overwrite the grid to agree with
    # s_waves while leaving that array alone -- leaving an object whose grid
    # lies about its own contents (gpts (64, 64) over a (4, 32, 32) array,
    # measured). The scan then completes and returns a result on the wrong
    # grid: 18.1 % low against the matched reference on a Si cell, with an
    # identical output shape, so nothing downstream can notice.
    #
    # So check first, while the grid still reports what the array actually is.
    # Checking after the match is useless, because the match is what destroys
    # the evidence. Grid.check_match paired with Accelerator.check_match is
    # the same guard iam.py:1948 already uses for a potential against its
    # waves -- energy is checked for the same reason as gpts/extent: build()
    # bakes self.energy into the array's form factors (k0, kn, the
    # relativistic mass correction and the interaction parameter all derive
    # from it), so a built array whose grid matches but whose energy does not
    # is exactly as stale as a gpts/extent mismatch, and _task_local's match
    # would silently overwrite .energy to agree with s_waves while those
    # baked-in form factors stay computed at the old one.
    #
    # The unbuilt case is untouched: it has no array yet, the match sets its
    # grid and energy, and build() then evaluates the form factors on the
    # right values -- which is what the preceding commit fixed.
    if not isinstance(transition_potential, TransitionPotential):
        transition_potential.grid.check_match(s_waves)
        transition_potential.accelerator.check_match(s_waves)

    transition_potential = transition_potential._task_local(match_to=s_waves)

    if isinstance(transition_potential, TransitionPotential):
        transition_potential = transition_potential.build()

    transition_potential = transition_potential.copy_to_device(s_matrix.device)
    Z = transition_potential.Z

    sites = _extract_scattering_sites(potential, sites)

    positions_np = np.asarray(scan.get_positions()).reshape((-1, 2))
    positions = xp.asarray(positions_np, dtype=get_dtype())
    n_positions = positions.shape[0]
    wave_vectors_xp = xp.asarray(wave_vectors_np, dtype=get_dtype())

    position_coefficients = complex_exponential(
        -2.0 * get_dtype()(np.pi)
        * positions[:, 0:1]
        * wave_vectors_xp[None, :, 0]
    ) * complex_exponential(
        -2.0 * get_dtype()(np.pi)
        * positions[:, 1:2]
        * wave_vectors_xp[None, :, 1]
    )

    ctf = CTF(semiangle_cutoff=s_matrix.semiangle_cutoff, energy=energy)
    ctf.grid.match(s_matrix.dummy_probes())
    alpha = (
        xp.sqrt(wave_vectors_xp[:, 0] ** 2 + wave_vectors_xp[:, 1] ** 2)
        * get_dtype()(ctf.wavelength)
    )
    phi = xp.arctan2(wave_vectors_xp[:, 1], wave_vectors_xp[:, 0])
    ctf_array = ctf._evaluate_from_angular_grid(alpha, phi)
    ctf_array = ctf_array / xp.sqrt(
        (ctf_array**2).sum(axis=-1, keepdims=True)
    )
    coefficients = (position_coefficients * ctf_array[None, :]).astype(
        complex_dtype
    )

    full_sampling = (extent[0] / gpts[0], extent[1] / gpts[1])
    full_sampling_arr = np.array(full_sampling, dtype=get_dtype())

    return _types.SimpleNamespace(
        transition_potential=transition_potential,
        Z=Z,
        potential=potential,
        energy=energy,
        extent=extent,
        gpts=gpts,
        xp=xp,
        complex_dtype=complex_dtype,
        scan=scan,
        detectors=detectors,
        wave_vectors_np=wave_vectors_np,
        n_k=n_k,
        s_waves=s_waves,
        antialias_aperture=antialias_aperture,
        propagator=propagator,
        transmissions=transmissions,
        sites=sites,
        positions=positions,
        n_positions=n_positions,
        coefficients=coefficients,
        full_sampling=full_sampling,
        full_sampling_arr=full_sampling_arr,
    )


def prism_transition_potential_scan(
    s_matrix: "SMatrix",
    transition_potentials,
    scan,
    detectors=None,
    sites=None,
    double_channel: bool = False,
    inelastic_crop: float | tuple[float, float] | None = None,
):
    """PRISM-EELS driver following Brown et al. (Phys. Rev. Research 1,
    033186, 2019).

    Supports any ``interpolation`` factor, ``downsample`` setting, and both
    single- and double-channel modes. The scatter and (optionally)
    double-channel propagation operate on a cropped grid at full resolution
    centered at each scattering site (Sec. IV B); when ``downsample`` is
    enabled the scattered result is Fourier-cropped to the downsampled
    resolution before per-position reduction.

    At ``interpolation=(1,1)`` with ``downsample=False`` the output is
    bit-equivalent (to float32 noise) to ``Probe.transition_potential_scan``
    at the matching ``double_channel`` setting.

    ``double_channel=True`` propagates the scattered state through the
    remaining potential slices to the exit before reducing per-position;
    ``double_channel=False`` (default) detects immediately at the scatter
    slice — Brown's single-channel approximation.

    Frozen-phonon ensemble averaging is handled at the ``SMatrix`` level
    (see ``SMatrix.transition_potential_scan``); Dask lazy evaluation is
    supported via the ``lazy`` parameter on that method.

    Parameters
    ----------
    s_matrix : SMatrix
        S-matrix specification (any ``interpolation``).
    transition_potentials : BaseTransitionPotential
        Atomic transition potential.
    scan : BaseScan or tuple
        Scan positions.
    detectors : BaseDetector or list, optional
        Detectors. Defaults to ``FlexibleAnnularDetector()``.
    sites : Atoms or SliceIndexedAtoms, optional
        Scattering sites. Auto-extracted from the potential if not given,
        following the same logic as
        ``transition_potential_multislice_and_detect``.
    inelastic_crop : float or tuple of float, optional
        Real-space side length [Å] of the window on which the transition
        potential ``H_n0`` and the scattered wave are evaluated, following
        Brown et al. Sec. IV B (their independent ``inelastic_crop`` factor).
        Smaller windows speed up the scatter and — most significantly — the
        double-channel inner propagation, at the cost of truncating the
        ``H_n0`` tails (cf. their Fig. 4 / Table II). If ``None`` (default)
        the full PRISM cell ``extent / interpolation`` is used (current
        behaviour). The window is clamped to the PRISM cell: values larger
        than ``extent / interpolation`` are not supported by this real-space
        reduction (they would admit aliased probe copies) and are clamped
        with a warning — exceeding the cell requires the beam-basis reduction
        (see the PRISM-EELS follow-up note).

    Returns
    -------
    BaseMeasurements, Waves or list of them
        One measurement per detector. A ``WavesDetector`` gives the ``Waves``
        at each scan position, which keep every member of an ensemble.
    """
    import warnings

    from abtem.core.fft import fft_interpolate
    from abtem.core.utils import safe_ceiling_int
    from abtem.multislice import (
        FreeSpacePropagator,
        _potential_ensemble_shape_and_metadata,
        _validate_potential_ensemble_indices,
        allocate_multislice_measurements,
        conventional_multislice_step,
    )
    from abtem.prism.utils import (
        batch_crop_2d,
        window_crop,
        wrapped_crop_2d,
    )
    from abtem.waves import Waves, _average_ensemble_axes

    ctx = _prism_eels_common_setup(
        s_matrix, transition_potentials, scan, detectors, sites
    )
    transition_potential = ctx.transition_potential
    Z = ctx.Z
    potential = ctx.potential
    energy = ctx.energy
    extent = ctx.extent
    gpts = ctx.gpts
    xp = ctx.xp
    complex_dtype = ctx.complex_dtype
    real_dtype = get_dtype(complex=False)
    scan = ctx.scan
    detectors = ctx.detectors
    n_k = ctx.n_k
    s_waves = ctx.s_waves
    transmissions = ctx.transmissions
    n_slices = len(transmissions)
    sites = ctx.sites
    positions = ctx.positions
    n_positions = ctx.n_positions
    coefficients = ctx.coefficients
    full_sampling = ctx.full_sampling
    full_sampling_arr = ctx.full_sampling_arr

    def _step(waves, transmission):
        return conventional_multislice_step(
            waves,
            potential_slice=transmission,
            propagator=ctx.propagator,
            antialias_aperture=ctx.antialias_aperture,
        )

    # --- Window properties ---
    interpolation = s_matrix.interpolation
    ds_gpts = s_matrix.downsampled_gpts
    full_sampling = (extent[0] / gpts[0], extent[1] / gpts[1])
    ds_sampling = (extent[0] / ds_gpts[0], extent[1] / ds_gpts[1])
    needs_downsample = ds_gpts != gpts

    scatter_window_gpts = (
        safe_ceiling_int(gpts[0] / interpolation[0]),
        safe_ceiling_int(gpts[1] / interpolation[1]),
    )
    detected_waves = _prism_eels_detected_waves(s_matrix, scan)
    output_window_gpts = detected_waves.gpts
    output_window_extent = detected_waves.extent
    scatter_window_extent = (
        scatter_window_gpts[0] * full_sampling[0],
        scatter_window_gpts[1] * full_sampling[1],
    )

    # --- Inelastic crop window (Brown et al. Sec. IV B, independent of the
    # interpolation factor) ---
    # The scatter and double-channel propagation run on this window; the
    # scattered result is then embedded (centered, zero-padded) back into
    # scatter_window_gpts before the per-position reduction so that the
    # detection grid — and hence the validated normalisation — is unchanged.
    # The window is clamped to the PRISM cell (scatter_window_gpts): a larger
    # window would admit aliased probe copies in this real-space reduction
    # and requires the beam-basis path instead.
    if inelastic_crop is None:
        inelastic_window_gpts = scatter_window_gpts
    else:
        if np.isscalar(inelastic_crop):
            inelastic_crop = (inelastic_crop, inelastic_crop)
        requested = (
            safe_ceiling_int(inelastic_crop[0] / full_sampling[0]),
            safe_ceiling_int(inelastic_crop[1] / full_sampling[1]),
        )
        inelastic_window_gpts = (
            min(requested[0], scatter_window_gpts[0]),
            min(requested[1], scatter_window_gpts[1]),
        )
        if (
            requested[0] > scatter_window_gpts[0]
            or requested[1] > scatter_window_gpts[1]
        ):
            warnings.warn(
                "inelastic_crop exceeds the PRISM cell "
                f"(extent / interpolation = {scatter_window_extent[0]:.2f} x "
                f"{scatter_window_extent[1]:.2f} A); clamping to the cell. "
                "Larger inelastic windows require the beam-basis reduction.",
                stacklevel=2,
            )
    inelastic_window_extent = (
        inelastic_window_gpts[0] * full_sampling[0],
        inelastic_window_gpts[1] * full_sampling[1],
    )

    def _embed_in_scatter_window(arr):
        # Place an inelastic_window_gpts-sized array (centered on the site)
        # into a scatter_window_gpts-sized zero array (also centered). When
        # the two match (inelastic_crop is None) this is a no-op.
        src = tuple(arr.shape[-2:])
        if src == tuple(scatter_window_gpts):
            return arr
        out = xp.zeros(
            arr.shape[:-2] + tuple(scatter_window_gpts), dtype=arr.dtype
        )
        o0 = (scatter_window_gpts[0] - src[0]) // 2
        o1 = (scatter_window_gpts[1] - src[1]) // 2
        out[..., o0 : o0 + src[0], o1 : o1 + src[1]] = arr
        return out

    # --- Pre-compute windowed TP (Brown et al. Sec. IV B) ---
    # Scatter and double-channel propagation operate on an
    # inelastic_window_gpts-sized grid centered at each site.
    _tp_real_origin = ifft2(
        transition_potential.array * energy2sigma(energy)
    )
    _tp_crop_corner = (
        -(inelastic_window_gpts[0] // 2),
        -(inelastic_window_gpts[1] // 2),
    )
    _tp_window_real = wrapped_crop_2d(
        _tp_real_origin, _tp_crop_corner, inelastic_window_gpts
    )
    _tp_window_k = fft2(_tp_window_real)
    _window_propagator = FreeSpacePropagator()

    _dummy_window_waves = Waves(
        xp.zeros((1,) + tuple(inelastic_window_gpts), dtype=complex_dtype),
        energy=energy,
        extent=inelastic_window_extent,
        ensemble_axes_metadata=[OrdinalAxis(values=(0,))],
    )
    full_sampling_arr = np.array(full_sampling, dtype=get_dtype())

    # Reduction helpers operate in the downsampled grid.
    pixel_positions = positions / xp.asarray(ds_sampling, dtype=get_dtype())

    # This driver processes one potential configuration per call and indexes
    # the measurement's ensemble axes with zeros accordingly -- which holds for
    # every SMatrix entry point, each of which passes a single-configuration
    # sub-potential. Called directly with a multi-configuration potential it
    # would silently return 1/num_configurations of the right answer, in a
    # plausible, correctly shaped, monotone thickness series. Refuse instead,
    # as prism_transition_potential_scan_beam_basis already does.
    if any(n > 1 for n in potential.ensemble_shape):
        raise NotImplementedError(
            "prism_transition_potential_scan processes one potential "
            f"configuration per call, got ensemble shape "
            f"{potential.ensemble_shape!r}. Iterate the configurations and "
            "average the results, as SMatrix.transition_potential_scan does."
        )

    # --- Exit planes ---
    exit_planes = potential.exit_planes
    n_exit = len(exit_planes)
    (
        extra_ensemble_axes_shape,
        extra_ensemble_axes_metadata,
    ) = _potential_ensemble_shape_and_metadata(potential)

    # --- Allocate measurements with the scan shape ---
    scan_axes_metadata = scan.ensemble_axes_metadata
    scan_shape = scan.shape
    measurements = allocate_multislice_measurements(
        detected_waves,
        detectors,
        extra_ensemble_axes_shape,
        extra_ensemble_axes_metadata,
    )

    # --- Chunk the reduction over scan positions ---
    #
    # A window smaller than the cell is cropped around the positions of a batch
    # (window_crop), and the bounding box of that crop spans every position
    # handed to it. Cropping around the *whole* scan would make the box -- and
    # the tensordot below -- scale with the scan's spatial extent rather than
    # with output_window_gpts: peak memory n_positions * (scan_span + window)^2,
    # growing with both factors as the field of view grows, which for a
    # production-sized PRISM-EELS scan is a single allocation of hundreds of GB.
    #
    # Chunking over spatially contiguous blocks of scan rows shrinks the
    # bounding box along with the block -- a strided block scheme would keep
    # the full box and gain nothing, since the box is set by the block's own
    # spatial spread, not its position count. Positions are already
    # flattened in scan-raster order (positions_np above), so a contiguous
    # range of the flat axis is a contiguous range of whole rows of
    # scan_shape's leading axis for any scan dimensionality, including the
    # 0-d single-point case (n_rows = row_cols = 1 below, one batch). A window
    # as large as the cell is reduced on the cell itself, so its box is the
    # cell for every batch.
    n_rows = scan_shape[0] if scan_shape else 1
    row_cols = int(np.prod(scan_shape[1:])) if len(scan_shape) > 1 else 1
    n_T_estimate = transition_potential.array.shape[0]
    n_k = coefficients.shape[-1]
    itemsize = np.dtype(complex_dtype).itemsize

    # First guess: convert the existing probe-batch memory budget (sized for
    # one position at output_window_gpts, with no bounding-box growth) into a
    # row count, dividing by the number of transitions sharing that budget.
    budget_positions = estimate_scan_batch_size(
        output_window_gpts, complex_dtype, s_matrix.device
    )
    rows_per_batch = max(
        1, budget_positions // max(1, n_T_estimate) // max(1, row_cols)
    )
    rows_per_batch = min(rows_per_batch, n_rows)

    # The guess ignores the scattered window held over the whole box and, for
    # a window smaller than the cell, the growth of the box with the batch --
    # largest when the batch covers a large fraction of the scan. It is
    # therefore verified even when it already covers the whole scan
    # (rows_per_batch == n_rows).
    if rows_per_batch > 1:
        # Verify the guess against the actual box a batch of this size
        # produces -- translation-invariant for a regular raster scan, so
        # the first candidate batch is representative -- and shrink until it
        # fits the same byte budget the guess was converted from.
        budget_bytes = (
            budget_positions * int(np.prod(output_window_gpts)) * itemsize
        )

        def _batch_bytes(rows):
            end = min(n_rows, rows) * row_cols
            _, size, _ = window_crop(pixel_positions[:end], output_window_gpts, ds_gpts)
            size_px = int(np.prod(size))
            # A box as large as the window is not cropped (batch_crop_2d).
            uncropped = tuple(size) == tuple(output_window_gpts)
            window_px = 0 if uncropped else int(np.prod(output_window_gpts))
            # bbox_scattered (n_T, n_k, *size), the dominant ``reduced`` tensor
            # (end, n_T, *size) and its cropped windows (end, n_T, *window) --
            # see _reduce_and_record below.
            planes = n_T_estimate * n_k * size_px
            planes += end * n_T_estimate * (size_px + window_px)
            return planes * itemsize

        while rows_per_batch > 1 and _batch_bytes(rows_per_batch) > budget_bytes:
            rows_per_batch = max(1, rows_per_batch // 2)

    row_batches = [
        (r, min(r + rows_per_batch, n_rows))
        for r in range(0, n_rows, rows_per_batch)
    ]

    # window_crop's result for a given batch depends only on that batch's own
    # positions, never on the site or exit plane -- but _reduce_and_record
    # runs once per (site, exit plane), so it is computed once per batch here
    # rather than in every one of those calls.
    row_batch_boxes = [
        window_crop(
            pixel_positions[row_start * row_cols : row_end * row_cols],
            output_window_gpts,
            ds_gpts,
        )
        for row_start, row_end in row_batches
    ]

    # --- Reduce, detect, accumulate helper ---
    def _reduce_and_record(scattered_window, site_xy, exit_idx):
        ds_sampling_arr = np.array(ds_sampling, dtype=get_dtype())
        site_pixel_ds = site_xy / ds_sampling_arr
        site_pixel_int_ds = np.rint(site_pixel_ds).astype(int)
        site_crop_corner_ds = (
            int(site_pixel_int_ds[0]) - output_window_gpts[0] // 2,
            int(site_pixel_int_ds[1]) - output_window_gpts[1] // 2,
        )
        n_T = scattered_window.shape[0]

        for (row_start, row_end), (
            reduce_crop_corner,
            reduce_size,
            reduce_corners,
        ) in zip(row_batches, row_batch_boxes):
            flat_start = row_start * row_cols
            flat_end = row_end * row_cols

            site_in_bbox = (
                site_crop_corner_ds[0] - reduce_crop_corner[0],
                site_crop_corner_ds[1] - reduce_crop_corner[1],
            )
            bbox_scattered = xp.zeros(
                scattered_window.shape[:-2] + tuple(reduce_size),
                dtype=complex_dtype,
            )
            for _n0 in range(-1, 2):
                for _n1 in range(-1, 2):
                    _r0 = site_in_bbox[0] + _n0 * ds_gpts[0]
                    _r1 = site_in_bbox[1] + _n1 * ds_gpts[1]
                    _s0 = max(0, -_r0)
                    _s1 = max(0, -_r1)
                    _d0 = max(0, _r0)
                    _d1 = max(0, _r1)
                    _e0 = min(reduce_size[0], _r0 + output_window_gpts[0])
                    _e1 = min(reduce_size[1], _r1 + output_window_gpts[1])
                    if _d0 >= _e0 or _d1 >= _e1:
                        continue
                    bbox_scattered[
                        ..., _d0:_e0, _d1:_e1
                    ] = scattered_window[
                        ...,
                        _s0 : _s0 + (_e0 - _d0),
                        _s1 : _s1 + (_e1 - _d1),
                    ]

            reduced = xp.tensordot(
                coefficients[flat_start:flat_end], bbox_scattered, axes=[-1, -3]
            )
            reduced = xp.moveaxis(reduced, 1, 0)
            waves_at_positions = batch_crop_2d(
                reduced, reduce_corners, output_window_gpts
            )

            batch_scan_shape = (
                (row_end - row_start,) + scan_shape[1:] if scan_shape else ()
            )
            position_waves_shape = (
                waves_at_positions.shape[:-3]
                + batch_scan_shape
                + waves_at_positions.shape[-2:]
            )
            waves_at_positions = waves_at_positions.reshape(
                position_waves_shape
            )

            # scan_axes_metadata[0] describes every position in the full
            # scan; some axis types (e.g. CustomScan's PositionsAxis) carry
            # an explicit per-position ``values`` tuple whose length Waves
            # validates against the array, so it must be restricted to this
            # batch's row range -- the same restriction dask's own ensemble
            # partitioning applies per block (AxisMetadata.__getitem__).
            # ScanAxis-like linear axes have no such tuple and are
            # unaffected by the slice.
            if scan_shape:
                batch_axes_metadata = [scan_axes_metadata[0][row_start:row_end]] + list(
                    scan_axes_metadata[1:]
                )
            else:
                batch_axes_metadata = []

            position_waves = Waves(
                waves_at_positions,
                energy=energy,
                extent=output_window_extent,
                metadata=detected_waves.metadata,
                ensemble_axes_metadata=[
                    OrdinalAxis(values=tuple(range(n_T)))
                ]
                + batch_axes_metadata,
            )

            # All detectors here see the same, not-yet-mutated
            # ``position_waves`` -- share one diffraction-pattern FFT across
            # them.
            with position_waves._share_diffraction_pattern_fft():
                for det_idx, detector in enumerate(detectors):
                    m = detector.detect(position_waves)
                    m = m.sum((0,))
                    # The measurement's leading axes are the potential's
                    # ensemble axes and then the exit-plane axis (see
                    # _potential_ensemble_shape_and_metadata, shared with the
                    # regular multislice driver). Indexing the plane part
                    # alone addressed the ensemble axis instead: this driver
                    # runs once per configuration with a length-1 ensemble
                    # axis, so an exit-plane slice starting at 1 or beyond
                    # selected nothing and the contribution was dropped in
                    # silence -- a whole thickness series came back zero.
                    indices = _validate_potential_ensemble_indices(
                        (0,) * len(potential.ensemble_shape), exit_idx, potential
                    )
                    # Only the slice entries survive the indexing and need
                    # broadcasting; integer ensemble indices drop their axis.
                    n_slice_axes = sum(isinstance(i, slice) for i in indices)
                    row_index = (
                        (slice(row_start, row_end),) if scan_shape else ()
                    )
                    measurements[det_idx].array[
                        indices + row_index
                    ] += m.array[(None,) * n_slice_axes]

    def _scatter_at_site(atom):
        site_xy = np.array(
            [atom.position[0], atom.position[1]], dtype=get_dtype()
        )
        site_pixel = site_xy / full_sampling_arr
        site_pixel_int = np.rint(site_pixel).astype(int)
        sub_pixel = xp.asarray(
            (site_pixel - site_pixel_int).reshape(1, 2), dtype=get_dtype(),
        )
        site_crop_corner = (
            int(site_pixel_int[0]) - inelastic_window_gpts[0] // 2,
            int(site_pixel_int[1]) - inelastic_window_gpts[1] // 2,
        )
        s_cropped = wrapped_crop_2d(
            s_waves.array, site_crop_corner, inelastic_window_gpts
        )
        shift_k = fft_shift_kernel(sub_pixel, inelastic_window_gpts)
        tp_shifted = ifft2(_tp_window_k * shift_k)
        sw = tp_shifted[:, None] * s_cropped[None, :]
        return sw, site_xy, site_crop_corner

    # --- Main loop ---
    for slice_index, transmission in enumerate(transmissions):
        s_waves = _step(s_waves, transmission)

        sites_this_slice = sites.get_atoms_in_slices(
            slice_index, atomic_number=Z
        )
        if len(sites_this_slice) == 0:
            continue

        if not double_channel:
            ep_start = bisect_left(exit_planes, slice_index)
            exit_idx = () if n_exit == 1 else (
                slice(ep_start, n_exit),
            )
            for atom in sites_this_slice:
                sw, site_xy, _ = _scatter_at_site(atom)
                sw = _embed_in_scatter_window(sw)
                if needs_downsample:
                    sw = fft_interpolate(
                        sw, output_window_gpts,
                        normalization="intensity",
                    )
                _reduce_and_record(sw, site_xy, exit_idx)
            continue

        site_xys = []
        site_crop_corners = []
        scattered_windows = []
        for atom in sites_this_slice:
            sw, site_xy, site_crop_corner = _scatter_at_site(atom)
            site_xys.append(site_xy)
            site_crop_corners.append(site_crop_corner)
            scattered_windows.append(sw)

        n_T_val = scattered_windows[0].shape[0]
        n_sites_slice = len(scattered_windows)

        # Double-channel: batch inner propagation across all sites in
        # this slice.  Shape: (n_sites, n_T * n_k, wh, ww) on the inelastic
        # window; embedded back into scatter_window_gpts at each exit plane.
        batched = xp.stack([
            sw.reshape((-1,) + tuple(inelastic_window_gpts))
            for sw in scattered_windows
        ])

        if slice_index in exit_planes:
            ep_idx = exit_planes.index(slice_index)
            for s_idx in range(n_sites_slice):
                sw_out = _embed_in_scatter_window(
                    batched[s_idx].reshape(
                        (n_T_val, n_k) + tuple(inelastic_window_gpts)
                    )
                )
                if needs_downsample:
                    sw_out = fft_interpolate(
                        sw_out, output_window_gpts,
                        normalization="intensity",
                    )
                _reduce_and_record(sw_out, site_xys[s_idx], ep_idx)

        for inner_idx, inner_transmission in enumerate(
            transmissions[slice_index + 1:]
        ):
            # Crop transmission for each site: (n_sites, 1, wh, ww).
            # Transmissions may carry a leading singleton ensemble dim
            # (shape (1, H, W)); squeeze to 2D before stacking.
            t_arr = inner_transmission.array
            if t_arr.ndim > 2:
                t_arr = t_arr[0]
            cropped_t = xp.stack([
                wrapped_crop_2d(t_arr, sc, inelastic_window_gpts)
                for sc in site_crop_corners
            ])[:, None]
            batched *= cropped_t

            kernel = _window_propagator.get_array(
                _dummy_window_waves,
                thickness=inner_transmission.slice_thickness[0],
            )
            batched = fft2_convolve(batched, kernel, overwrite_x=True)

            abs_inner = slice_index + 1 + inner_idx
            if abs_inner in exit_planes:
                ep_idx = exit_planes.index(abs_inner)
                for s_idx in range(n_sites_slice):
                    sw_out = _embed_in_scatter_window(
                        batched[s_idx].reshape(
                            (n_T_val, n_k) + tuple(inelastic_window_gpts)
                        )
                    )
                    if needs_downsample:
                        sw_out = fft_interpolate(
                            sw_out, output_window_gpts,
                            normalization="intensity",
                        )
                    _reduce_and_record(
                        sw_out, site_xys[s_idx], ep_idx
                    )

    # Average the ensemble axes, but do not squeeze: SMatrix calls this driver
    # once per dask block and per potential-ensemble member, and both keep the
    # scan axis (the lazy branch declares ``chunks += scan.shape``, the eager
    # branch allocates from the detected waves of the scan). A single-position
    # scan therefore keeps its position axis here, and
    # SMatrix.transition_potential_scan squeezes it once on the assembled
    # result with the module-level reduce_ensemble, as
    # Waves.transition_potential_multislice does.
    measurements = [_average_ensemble_axes(m) for m in measurements]

    if len(measurements) == 1:
        return measurements[0]
    return measurements


def _check_beam_basis_options(
    double_channel,
    partitions_s1=None,
    partitions_s2=None,
    n_angular=6,
    collection_angle=None,
    focal_backprop=None,
):
    """Refuse BiP-PRISM options that would have no effect.

    An ignored option lets a user believe they ran BiP-PRISM when they did not,
    so each one raises instead.
    """
    from abtem.prism._bipartite import focal_backprop_distance

    for name, value in (("partitions_s1", partitions_s1),
                        ("partitions_s2", partitions_s2)):
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(
                f"{name} must be None or an integer >= 1, got {value!r}"
            )
    if (
        isinstance(n_angular, bool)
        or not isinstance(n_angular, (int, np.integer))
        or n_angular < 1
    ):
        raise ValueError(f"n_angular must be an integer >= 1, got {n_angular!r}")
    if not double_channel:
        for name, value in (("partitions_s2", partitions_s2),
                            ("collection_angle", collection_angle)):
            if value is not None:
                raise ValueError(
                    f"{name} applies only to the double-channel S2 matrix; "
                    "set double_channel=True, or leave it None."
                )
    if focal_backprop is not None:
        if partitions_s1 is None:
            raise ValueError(
                "focal_backprop applies only to the S1 partition; set "
                "partitions_s1, or leave focal_backprop None."
            )
        focal_backprop_distance(1.0, focal_backprop)  # validates the value
    if collection_angle is not None and not collection_angle > 0:
        raise ValueError(
            f"collection_angle must be positive, got {collection_angle!r}"
        )


def _check_single_channel_detectors(detectors, double_channel):
    """Refuse detectors that read the phase or the real-space frame of the field of a
    single-channel beam-basis reduction.

    That reduction Fourier-transforms the field of each site in the window around the
    site, without moving it back to the cell frame the real-space driver detects in.
    Intensities in reciprocal space do not depend on the frame; a `WavesDetector`
    would sum fields shifted by the offsets of the sites, a real-space
    `PixelatedDetector` would place the intensities wrongly, and the `margin` and
    `window_func` of a `PixelatedDetector` would crop or taper the wrong pixels.
    """
    if double_channel:
        return

    from abtem.detectors import PixelatedDetector, WavesDetector

    for detector in detectors:
        if isinstance(detector, WavesDetector) or (
            isinstance(detector, PixelatedDetector) and not detector.reciprocal_space
        ):
            reason = "reads the phase or the real-space frame of the scattered field"
        elif isinstance(detector, PixelatedDetector) and (
            detector.window_func is not None or np.any(np.asarray(detector.margin))
        ):
            reason = (
                "crops (`margin`) or tapers (`window_func`) the real-space scattered "
                "field before detecting"
            )
        else:
            continue
        raise NotImplementedError(
            f"{type(detector).__name__} {reason}, which the single-channel "
            "beam-basis reduction does not return to the cell frame. Use "
            "`double_channel=True` or `reduction='real_space'`, or a detector of "
            "reciprocal-space intensities without `margin` or `window_func`."
        )


def _check_collection_angle(s_matrix, detectors, collection_angle):
    """Refuse a ``collection_angle`` that drops beams a detector collects.

    S2 is built only on the beams within the collection disk, so a detector
    that collects beams outside it reads zero there and the map comes out too
    low. The final ionization slice has no subsequent antialiasing propagation,
    so transition potentials can populate every beam of the native grid.
    """
    from abtem.core.energy import energy2wavelength
    from abtem.core.fft import fft_crop
    from abtem.detectors import (
        AnnularDetector,
        PixelatedDetector,
        WavesDetector,
        _AbstractRadialDetector,
    )
    from abtem.measurements import _annular_detector_mask
    from abtem.waves import Waves

    if collection_angle is None:
        return
    gpts = tuple(s_matrix.gpts)
    sampling = tuple(e / n for e, n in zip(s_matrix.extent, gpts))
    wavelength = energy2wavelength(s_matrix.energy)
    # Scattering angles [mrad] of the grid beams, in the same units as the
    # collection disk |k| <= collection_angle / 1e3 / wavelength of the driver.
    alpha_y, alpha_x = np.meshgrid(
        np.fft.fftfreq(gpts[0], d=sampling[0]) * wavelength * 1e3,
        np.fft.fftfreq(gpts[1], d=sampling[1]) * wavelength * 1e3,
        indexing="ij",
    )
    alpha = np.hypot(alpha_y, alpha_x)
    outside = alpha > collection_angle
    if not outside.any():
        return

    waves = Waves(
        np.zeros(gpts, dtype=get_dtype(complex=True)),
        energy=s_matrix.energy,
        extent=s_matrix.extent,
        metadata=s_matrix.dummy_probes().metadata,
    )
    for detector in detectors:
        if isinstance(detector, AnnularDetector):
            inner, outer = detector.angular_limits(waves)
            collected = _annular_detector_mask(
                gpts=gpts,
                sampling=waves.angular_sampling,
                inner=inner,
                outer=outer,
                offset=detector.offset,
                sensitivity=detector.sensitivity,
            ) != 0
        elif isinstance(detector, _AbstractRadialDetector):
            # Use the detector's binned outer edge and nearest-pixel offset,
            # including clipping at the grid boundary without wrapping.
            inner, outer = detector.angular_limits(waves)
            collected = _polar_detector_bins(
                gpts=gpts,
                sampling=waves.angular_sampling,
                inner=inner,
                outer=outer,
                nbins_radial=1,
                nbins_azimuthal=1,
                offset=detector.offset,
                fftshift=False,
            ) >= 0
        elif (
            isinstance(detector, PixelatedDetector) and detector.reciprocal_space
        ) or isinstance(detector, WavesDetector):
            crop_gpts = (
                detector._crop_gpts(waves)
                if isinstance(detector, PixelatedDetector)
                else detector.gpts or gpts
            )
            # Numeric angles round outwards to pixels; string angles also crop
            # rectangles, whose corners extend beyond the nominal angle.
            crop_gpts = tuple(min(n, m) for n, m in zip(gpts, crop_gpts))
            collected = fft_crop(
                np.ones(crop_gpts, dtype=bool), new_shape=gpts
            )
        else:
            # Real-space intensity and unknown detector transforms may depend
            # on every Fourier beam.
            collected = np.ones_like(outside)
        if (outside & collected).any():
            needed = float(alpha[collected].max())
            raise ValueError(
                f"collection_angle={collection_angle} mrad is smaller than the "
                f"angles {type(detector).__name__} collects (up to {needed:.4g} "
                "mrad). S2 is built only within the collection disk, so the "
                "detector would read zero outside it and the map would be too "
                f"low. Set collection_angle >= {needed:.4g}, limit the outer "
                "angle of the detector, or leave collection_angle None."
            )


def prism_transition_potential_scan_beam_basis(
    s_matrix: "SMatrix",
    transition_potentials,
    scan,
    detectors=None,
    sites=None,
    double_channel: bool = True,
    inelastic_crop: float | tuple[float, float] | None = None,
    partitions_s1: int | None = None,
    partitions_s2: int | None = None,
    n_angular: int = 6,
    mag_preserve: bool = True,
    collection_angle: float | None = None,
    focal_backprop: str | float | None = None,
):
    """PRISM-EELS beam-basis reduction (Brown et al. Sec. IV B / Eq. dropped
    in supplementary; ``PRISM_double_channeling_nanoparticle.m``) — the
    accuracy-oriented alternative to :func:`prism_transition_potential_scan`.

    Implements Brown's beam-basis contraction (un-reduced S-matrix columns
    against a transition-potential window, *before* applying the periodic
    position phase ramps). This was originally pursued (GitHub issue
    abTEM/abTEM#293) to let the transition-potential window *exceed* the
    real-space driver's PRISM-cell cap, in the hope of fixing the
    delocalized-edge truncation error at ``interpolation > 1``. **That goal
    turned out to be unfounded:** the interpolation-decimated PRISM probe is
    exactly periodic with the PRISM cell (``extent / interpolation``), so a
    window larger than the cell multiplies the transition-potential tail
    against an exact *copy* of the probe peak — adding spurious signal rather
    than recovering accuracy. A direct experiment (issue #293, Update 4)
    confirms the shape error is flat-to-worse as the window grows past the
    cell, and Brown's own published run uses a window *smaller* than the cell.
    ``inelastic_crop`` is therefore clamped to the cell, exactly like the
    real-space driver. This function is kept as a **validated, independent
    re-derivation** of Brown's reduction (bit-exact at ``interpolation=1``);
    it does not — and now appears it cannot — beat the real-space path on
    delocalized-edge accuracy. The lever for delocalized edges is a larger
    cell (lower ``interpolation`` or a bigger supercell), not a larger window.

    Normalisation derivation (validated bit-exact against
    ``Probe.transition_potential_scan`` at ``interpolation=(1, 1)`` for both
    single- and double-channel; see ``project_prism_eels_beam_basis_convention``
    memory note): for an abtem ``fft2``/``ifft2`` pair (unnormalised forward,
    ``1/N`` inverse),

    .. code-block::

        fft2(forward_propagate(psi))[q] = N * sum_r conj(S2[q, r]) * psi[r]

    where ``N = prod(gpts)`` and ``S2[q]`` is built by reverse-propagating
    ``ifft2(delta_q)`` through the remaining slices with
    ``conventional_multislice_step(..., conjugate=True, transpose=True)``.
    The full contraction is

    .. code-block::

        SHn0[q, k]    = N * sum_{r in window} conj(S2[q, r]) * H(r) * S1[k, r]
        recip[pos, q] = sum_k coeff[pos, k] * SHn0[q, k]

    **Limitations** (this is a validated reference implementation, not an
    optimised production path — see GitHub issue abTEM/abTEM#293):

    - ``inelastic_crop`` exceeding the PRISM cell is clamped (with a warning):
      it is not a useful regime — see the docstring intro.
    - ``S2`` (double-channel) is built over the *full* native reciprocal grid
      (``prod(gpts)`` beams). Memory and compute scale as ``O(prod(gpts)^2)``
      per scattering site per slice — only practical for small grids.
    - Single exit plane only (``len(potential.exit_planes) == 1``).
    - One potential configuration per call. ``SMatrix.transition_potential_scan``
      iterates the frozen-phonon configurations and averages them.
    - No ``downsample`` support (``s_matrix.downsampled_gpts == s_matrix.gpts``).
    - Eager only; no Dask laziness.

    Parameters
    ----------
    s_matrix : SMatrix
        S-matrix specification (any ``interpolation``).
    transition_potentials : BaseTransitionPotential
        Atomic transition potential.
    scan : BaseScan or tuple
        Scan positions.
    detectors : BaseDetector or list, optional
        Detectors. Defaults to ``FlexibleAnnularDetector()``.
    sites : Atoms or SliceIndexedAtoms, optional
        Scattering sites. Auto-extracted from the potential if not given.
    double_channel : bool, optional
        If ``True`` (default), propagate the scattered state to the exit via
        a reverse-multislice ``S2`` before reducing. If ``False``, detect
        immediately at the scatter slice (single-channel): ``S2`` is then
        trivial — the contraction reduces to an FFT of the windowed
        scattered field directly, no reverse multislice needed. That field stays
        in the window around each site, not in the cell frame, so ``False``
        raises a ``NotImplementedError`` for a ``WavesDetector``, a real-space
        ``PixelatedDetector`` and a ``PixelatedDetector`` with ``margin`` or
        ``window_func``.
    inelastic_crop : float or tuple of float, optional
        Real-space side length [Å] of the window on which ``H_n0`` and the
        scattered wave are evaluated. Clamped to the PRISM cell
        (``extent / interpolation``) with a warning if larger — see
        Limitations above. If ``None`` (default), the PRISM cell is used,
        matching the real-space driver's default window.
    partitions_s1, partitions_s2 : int or None, optional
        Enable **BiP-PRISM** beam partitioning (paper Alg. 5). When set, ``S1``
        (aperture beams) and/or ``S2`` (detector/reciprocal-grid beams) are built
        on a sparse hex-ring **parent** set with ``partitions_*`` radial rings
        (``n_radial`` in the paper) and reconstructed locally at each ionized atom
        by windowed natural-neighbor interpolation. ``None`` (default) builds the
        full (unpartitioned) matrices — the exact beam-basis path. The
        full-parent limit is exact (paper eq-part-exact); at finite parent counts
        the on-atom reconstruction error governs the total error (locality result).
        ``partitions_s2`` requires ``double_channel=True``.
    n_angular : int, optional
        Base azimuthal parent sampling; hex ring ``i`` carries ``n_angular*(1+i)``
        samples (default 6). Shared by the ``S1`` and ``S2`` partitions.
    mag_preserve : bool, optional
        Apply the magnitude-preserving reconstruction (paper eq-magpreserve,
        default ``True``) that counters the amplitude loss of the convex complex
        average — required for quantitatively correct absolute map intensity.
    collection_angle : float or None, optional
        S2 detector-collection semiangle [mrad]. When set, ``S2`` is built only on
        the reciprocal-grid beams inside ``|k| <= collection_angle/1e3/lambda`` (the
        detector disk) instead of the full native grid — the BiP-PRISM map regime
        (paper Alg. 5). This leaves the detector-integrated map unchanged as long as
        the disk covers the detector's outer angle (the beam-basis reduction already
        computes ``I = sum_q |a_q|^2``), while making ``partitions_s2`` far more
        accurate at low parent counts (the S2 columns are smooth over the small
        disk) and cheaper to build. ``None`` (default) uses the full grid.
        Requires ``double_channel=True``. A ``ValueError`` is raised if the disk
        is smaller than the angles a detector collects.
    focal_backprop : {"centroid"}, float or None, optional
        S1-only accuracy lever (paper Sec. 3.3.6, "Fix 2"). When set, the S1 parent
        columns are Fresnel back-propagated to the scattering-centroid plane before
        the windowed NNW interpolation and forward-propagated back afterwards — the
        resulting interpolation may improve accuracy for some specimens. A cropped
        Fresnel round trip is approximate and is bypassed when all parents are
        retained, preserving the exact full-parent limit.
        ``"centroid"`` back-propagates half the traversed depth; a float ``f`` uses
        ``f * depth``. Applies only to ``partitions_s1`` (the detector-side ``S2``
        parents have no crossover plane), and raises ``ValueError`` without it.
        ``None`` (default) disables it.

    Returns
    -------
    BaseMeasurements or list of BaseMeasurements
        One measurement per detector.
    """
    import warnings

    from abtem.core.utils import get_dtype, safe_ceiling_int
    from abtem.multislice import (
        allocate_multislice_measurements,
        conventional_multislice_step,
    )
    from abtem.multislice import _free_space_propagator_array
    from abtem.prism import _bipartite as bipartite
    from abtem.prism import _eels_contract as eels_contract
    from abtem.prism._bipartite import (
        focal_backprop_distance,
        fresnel_margin,
        natural_neighbor_weights,
        pad_window,
        select_parent_beams,
        windowed_reconstruct,
    )
    from abtem.prism.utils import wrapped_crop_2d
    from abtem.waves import Waves

    _check_beam_basis_options(
        double_channel, partitions_s1, partitions_s2, n_angular,
        collection_angle, focal_backprop,
    )

    # Select the S1 parents first, so that the setup builds only their columns.
    p1_idx = k_par1 = None
    if partitions_s1 is not None:
        all_wave_vectors = s_matrix.wave_vectors
        all_wave_vectors = np.array(
            all_wave_vectors.get()
            if hasattr(all_wave_vectors, "get")
            else all_wave_vectors
        )
        p1_idx = select_parent_beams(all_wave_vectors, partitions_s1, n_angular)
        k_par1 = all_wave_vectors[p1_idx]

    ctx = _prism_eels_common_setup(
        s_matrix, transition_potentials, scan, detectors, sites,
        s1_wave_vectors=k_par1,
    )
    _check_single_channel_detectors(ctx.detectors, double_channel)
    _check_collection_angle(s_matrix, ctx.detectors, collection_angle)
    transition_potential = ctx.transition_potential
    Z = ctx.Z
    potential = ctx.potential
    energy = ctx.energy
    extent = ctx.extent
    gpts = ctx.gpts
    xp = ctx.xp
    complex_dtype = ctx.complex_dtype
    scan = ctx.scan
    detectors = ctx.detectors
    n_k = ctx.n_k
    s_waves = ctx.s_waves
    transmissions = ctx.transmissions
    sites = ctx.sites
    positions = ctx.positions
    n_positions = ctx.n_positions
    coefficients = ctx.coefficients
    full_sampling = ctx.full_sampling
    full_sampling_arr = ctx.full_sampling_arr

    if s_matrix.downsampled_gpts != gpts:
        raise NotImplementedError(
            "PRISM-EELS beam-basis does not yet support downsample "
            "(s_matrix.downsampled_gpts != s_matrix.gpts)."
        )

    # One configuration per call: SMatrix.transition_potential_scan hands each
    # configuration over as a sub-potential with length-1 ensemble axes. A
    # multi-configuration potential would give 1/num_configurations of the
    # right answer, so refuse it, as prism_transition_potential_scan does.
    if any(n > 1 for n in potential.ensemble_shape):
        raise NotImplementedError(
            "prism_transition_potential_scan_beam_basis processes one potential "
            f"configuration per call, got ensemble shape "
            f"{potential.ensemble_shape!r}. Iterate the configurations and "
            "average the results, as SMatrix.transition_potential_scan does."
        )

    exit_planes = potential.exit_planes
    if len(exit_planes) != 1:
        raise NotImplementedError(
            "PRISM-EELS beam-basis only supports a single exit plane "
            f"(got {len(exit_planes)})."
        )

    def _step(waves, transmission, **kwargs):
        return conventional_multislice_step(
            waves,
            potential_slice=transmission,
            propagator=ctx.propagator,
            antialias_aperture=ctx.antialias_aperture,
            **kwargs,
        )

    tp_k = transition_potential.array * energy2sigma(energy)
    n_T = tp_k.shape[0]
    n_pix = gpts[0] * gpts[1]

    interpolation = s_matrix.interpolation

    cell_gpts = (
        safe_ceiling_int(gpts[0] / interpolation[0]),
        safe_ceiling_int(gpts[1] / interpolation[1]),
    )
    cell_extent = (
        cell_gpts[0] * full_sampling[0],
        cell_gpts[1] * full_sampling[1],
    )
    prism_region = (cell_extent[0] / 2, cell_extent[1] / 2)

    if inelastic_crop is None:
        window_gpts = cell_gpts
    else:
        if np.isscalar(inelastic_crop):
            inelastic_crop = (inelastic_crop, inelastic_crop)
        window_gpts = (
            min(gpts[0], safe_ceiling_int(inelastic_crop[0] / full_sampling[0])),
            min(gpts[1], safe_ceiling_int(inelastic_crop[1] / full_sampling[1])),
        )

    if window_gpts[0] > cell_gpts[0] or window_gpts[1] > cell_gpts[1]:
        warnings.warn(
            "PRISM-EELS beam-basis: inelastic_crop exceeding the PRISM cell "
            "(extent / interpolation) does not improve accuracy and is "
            "clamped to the cell. The interpolation-decimated PRISM probe is "
            "exactly cell-periodic, so a larger window multiplies the "
            "transition-potential tail against a copy of the probe peak "
            "(spurious signal, not recovered accuracy) — see GitHub issue "
            "abTEM/abTEM#293, Update 4. The lever for delocalized edges is a "
            "larger cell (lower interpolation / bigger supercell).",
            stacklevel=2,
        )
        window_gpts = (
            min(window_gpts[0], cell_gpts[0]),
            min(window_gpts[1], cell_gpts[1]),
        )

    # --- Beam partitioning setup (BiP-PRISM, paper Alg. 5) ---------------------
    # Build S1 / S2 on sparse hex-ring parent beams and reconstruct the full beam
    # set locally at each atom (windowed NNW). ``None`` = exact unpartitioned path.
    # (n_k, 2) aperture beams [1/Å]. With partitions_s1, ctx.s_waves already
    # holds only the Bp1 parent columns.
    wave_vectors_np = ctx.wave_vectors_np
    w1 = None
    if partitions_s1 is not None:
        w1 = natural_neighbor_weights(k_par1, wave_vectors_np, sparse=True)

    # Focal back-propagation (S1 only, paper Sec. 3.3.6): static prep. The per-slice
    # back-propagation distance (centroid = half the traversed depth) is computed in
    # the loop from the cumulative slice thickness.
    do_focal_s1 = (
        partitions_s1 is not None
        and len(p1_idx) < n_k
        and bool(focal_backprop)
    )
    if do_focal_s1:
        from abtem.core.energy import energy2wavelength

        fb_wavelength = energy2wavelength(energy)
        fb_cumthick = np.cumsum(np.asarray(potential.slice_thickness, dtype=float))
        # Max transverse carrier frequency of the re-tilted S1 columns = the
        # aperture-disk radius (a conservative upper bound on the discrete beam
        # frequencies), which sets the Fresnel lateral spread for the window margin.
        fb_kmax = s_matrix.semiangle_cutoff / 1e3 / fb_wavelength

    # S2 output-beam set: the detector-collection disk (BiP-PRISM map regime) when
    # ``collection_angle`` is given, else the full native reciprocal grid (PR #289
    # behaviour). Columns ``a_q`` are scattered back onto the grid before the
    # detector integrates ``|a_q|^2``, so the map is unchanged when the disk covers
    # the detector's outer angle. When ``partitions_s2`` is set, only the Bp2
    # hex-ring parent beams of this set are built and the rest are reconstructed.
    s2_rows = s2_cols = k_s2 = w2 = k_par2 = None
    s2_build_rows = s2_build_cols = None
    if double_channel:
        from abtem.core.energy import energy2wavelength

        fy = np.fft.fftfreq(gpts[0], d=full_sampling[0])
        fx = np.fft.fftfreq(gpts[1], d=full_sampling[1])
        KY, KX = np.meshgrid(fy, fx, indexing="ij")
        if collection_angle is not None:
            k_max = collection_angle / 1e3 / energy2wavelength(energy)
            s2_mask = (KY**2 + KX**2) <= k_max**2
        else:
            s2_mask = np.ones(tuple(gpts), dtype=bool)
        rows_nz, cols_nz = np.nonzero(s2_mask)  # row-major (C) order
        s2_rows = rows_nz.astype(int)
        s2_cols = cols_nz.astype(int)
        k_s2 = np.stack([KY[s2_mask], KX[s2_mask]], axis=1)  # (n_s2, 2)
        if partitions_s2 is not None:
            p2_idx = select_parent_beams(k_s2, partitions_s2, n_angular)
            k_par2 = k_s2[p2_idx]
            w2 = natural_neighbor_weights(k_par2, k_s2, sparse=True)
            s2_build_rows = s2_rows[p2_idx]
            s2_build_cols = s2_cols[p2_idx]
        else:
            s2_build_rows = s2_rows
            s2_build_cols = s2_cols
    n_s2 = 0 if s2_rows is None else len(s2_rows)

    geometry1 = geometry2 = None
    if partitions_s1 is not None:
        geometry1 = bipartite._prepare_reconstruction_geometry(
            w1, k_par1, wave_vectors_np, xp, s_waves.array.dtype
        )
    if double_channel and partitions_s2 is not None:
        geometry2 = bipartite._prepare_reconstruction_geometry(
            w2, k_par2, k_s2, xp, complex_dtype
        )

    # --- Allocate measurements (full scan shape; identical pattern to the
    # real-space driver, single exit plane). ---
    # The real-space driver detects on the PRISM cell, even when the
    # transition-potential crop is smaller. Double-channel uses the native
    # output-beam grid instead. With abTEM's unnormalized forward FFT, Parseval
    # sums scale with the detection pixel count, so compensate amplitudes by
    # sqrt(N_cell / N_native), independent of the transition-potential crop.
    detect_gpts = gpts if double_channel else cell_gpts
    s2_detector_scale = float(np.sqrt(np.prod(cell_gpts) / np.prod(gpts)))
    detect_extent = (
        detect_gpts[0] * full_sampling[0],
        detect_gpts[1] * full_sampling[1],
    )

    scan_shape = scan.shape
    # The same grid and metadata that the SMatrix entry point declares for its
    # lazy measurements, so that eager and lazy results agree.
    detected_waves = _prism_eels_detected_waves(
        s_matrix, scan, native=double_channel
    )
    assert tuple(detected_waves.gpts) == tuple(detect_gpts)
    # Length-1 axes for the ensemble axes of the potential (one configuration
    # per call), as in the real-space driver.
    measurements = allocate_multislice_measurements(
        detected_waves,
        detectors,
        potential.ensemble_shape,
        potential.ensemble_axes_metadata,
    )
    ensemble_index = (0,) * len(potential.ensemble_shape)

    def _detect_and_accumulate(recip_full, mask):
        # recip_full: (n_T, n_masked, *detect_gpts) reciprocal-space.
        real_full = ifft2(recip_full)
        wave = Waves(
            real_full,
            energy=energy,
            extent=detect_extent,
            ensemble_axes_metadata=[
                OrdinalAxis(values=tuple(range(n_T))),
                OrdinalAxis(values=tuple(range(int(mask.sum())))),
            ],
        )
        # All detectors here see the same, not-yet-mutated ``wave`` -- share
        # one diffraction-pattern FFT across them.
        with wave._share_diffraction_pattern_fft():
            for det_idx, detector in enumerate(detectors):
                m = detector.detect(wave)
                m = m.sum((0,))
                full_partial = xp.zeros(
                    (n_positions,) + m.array.shape[1:], dtype=m.array.dtype
                )
                full_partial[mask] = m.array
                full_partial = copy_to_device(
                    full_partial, measurements[det_idx].array
                )
                measurements[det_idx].array[ensemble_index] += (
                    full_partial.reshape(scan_shape + m.array.shape[1:])
                )

    def _site_mask(site_xy):
        mask = xp.ones(n_positions, dtype=bool)
        if interpolation[0] > 1:
            mask &= (
                xp.abs(positions[:, 0] - site_xy[0])
                % (extent[0] - prism_region[0])
            ) <= prism_region[0]
        if interpolation[1] > 1:
            mask &= (
                xp.abs(positions[:, 1] - site_xy[1])
                % (extent[1] - prism_region[1])
            ) <= prism_region[1]
        return mask

    # --- Main loop ---
    warned_empty_mask = False
    for slice_index, transmission in enumerate(transmissions):
        # Atom crops below are gathered copies, so no previous slice cache is
        # kept alive through a view while the next slice is propagated.
        s1_reconstructed = s2_reconstructed = None
        s_waves = _step(s_waves, transmission)

        sites_this_slice = sites.get_atoms_in_slices(slice_index, atomic_number=Z)
        if len(sites_this_slice) == 0:
            continue

        # Determine contributing sites before spending reconstruction work.
        # Retain masks only within a bounded cache; for large
        # scans regenerate each active site's mask when processing that atom.
        keep_masks = len(sites_this_slice) * n_positions <= (1 << 25)
        active_sites = []
        for atom in sites_this_slice:
            site_xy = np.asarray(atom.position[:2], dtype=get_dtype())
            mask = _site_mask(site_xy)
            if not bool(mask.any()):
                if not warned_empty_mask:
                    warnings.warn(
                        "PRISM-EELS beam-basis: at least one ionization site "
                        "has no scan position within its PRISM window "
                        "(extent / interpolation, cropped to half that per "
                        "axis) -- the scan is too coarse relative to "
                        "`interpolation` for that site to contribute "
                        "anything. Such sites are skipped (equivalent to a "
                        "zero contribution); use a denser scan or lower "
                        "`interpolation` if this is unintended.",
                        stacklevel=2,
                    )
                    warned_empty_mask = True
                continue

            active_sites.append((site_xy, mask if keep_masks else None))
        if not active_sites:
            continue

        # S1 focal back-propagation: bring the parent columns to the scattering
        # centroid plane once per slice (full grid, shared across atoms).
        s1_bp = None
        back_distance = 0.0
        if do_focal_s1:
            back_distance = focal_backprop_distance(
                float(fb_cumthick[slice_index]), focal_backprop
            )
            if back_distance:
                back_kernel = _free_space_propagator_array(
                    -back_distance, tuple(gpts), full_sampling, energy,
                    s_matrix.device,
                )
                s1_bp = ifft2(fft2(s_waves.array) * back_kernel)  # (Bp1, *gpts)
                # The padded window size and its forward propagator depend only
                # on the slice, not on the atom.
                fb_margin = fresnel_margin(
                    back_distance, fb_wavelength, fb_kmax, full_sampling, gpts
                )
                fb_pad_gpts = tuple(
                    len(pad_window(0, w, fb_margin, n)[0])
                    for w, n in zip(window_gpts, gpts)
                )
                fwd_kernel = _free_space_propagator_array(
                    back_distance, fb_pad_gpts, full_sampling, energy,
                    s_matrix.device,
                )

        s2_full = None
        if double_channel:
            # Build S2 by reverse multislice (conjugate transmission, transposed
            # propagate order) of reciprocal-pixel delta functions, over the S2
            # build set: every beam of the S2 output set (full grid or detector
            # disk) when unpartitioned, or only its Bp2 hex-ring parent beams when
            # ``partitions_s2`` is set (the S2 build-cost / memory win).
            n_build = len(s2_build_rows)
            delta_k = xp.zeros((n_build,) + tuple(gpts), dtype=complex_dtype)
            delta_k[
                xp.arange(n_build),
                xp.asarray(s2_build_rows),
                xp.asarray(s2_build_cols),
            ] = 1.0
            s2_array = ifft2(delta_k)
            s2_waves = Waves(
                s2_array,
                energy=energy,
                extent=extent,
                ensemble_axes_metadata=[OrdinalAxis(values=tuple(range(n_build)))],
            )
            for t in reversed(transmissions[slice_index + 1 :]):
                s2_waves = _step(s2_waves, t, conjugate=True, transpose=True)
            s2_full = s2_waves.array  # (n_build, *gpts): n_pix exact OR Bp2 parents
            s2_phase = s2_parent_phase = s2_support = None
            if partitions_s2 is not None and slice_index + 1 < len(transmissions):
                # Adjoint columns have positive spatial carriers and accumulate
                # the negative-distance vacuum phase after the ionization slice.
                # Remove only its unit phase before interpolation: the antialias
                # amplitudes belong to the multislice operator and must survive.
                remaining_depth = float(
                    np.sum(potential.slice_thickness[slice_index + 1:])
                )
                kernel = _free_space_propagator_array(
                    -remaining_depth, tuple(gpts), full_sampling, energy,
                    s_matrix.device,
                )
                s2_phase = xp.exp(
                    1j * xp.angle(kernel[xp.asarray(s2_rows), xp.asarray(s2_cols)])
                )
                s2_parent_phase = s2_phase[xp.asarray(p2_idx), None, None].conj()
                aperture = ctx.antialias_aperture.get_array(s2_waves)
                s2_support = aperture[xp.asarray(s2_rows), xp.asarray(s2_cols)] > 0


        reconstruction_budget = bipartite._EELS_RECONSTRUCTION_BYTES
        if partitions_s1 is not None:
            s1_reconstructed = bipartite._reconstruct_slice(
                s_waves.array, w1, k_par1, wave_vectors_np, extent, gpts,
                n_active=len(active_sites), window_gpts=window_gpts,
                budget=reconstruction_budget, focal=s1_bp is not None,
                mag_preserve=mag_preserve, geometry=geometry1,
            )
            if s1_reconstructed is not None:
                reconstruction_budget -= s1_reconstructed.nbytes
        if double_channel and partitions_s2 is not None:
            s2_reconstructed = bipartite._reconstruct_slice(
                s2_full, w2, k_par2, k_s2, extent, gpts,
                n_active=len(active_sites), window_gpts=window_gpts,
                budget=reconstruction_budget, mag_preserve=mag_preserve,
                geometry=geometry2, parent_phase=s2_parent_phase,
                target_phase=s2_phase, support=s2_support,
            )

        for site_xy, mask in active_sites:
            if mask is None:
                mask = _site_mask(site_xy)

            coeff_masked = coefficients[mask]  # (n_masked, n_k)

            site_pixel = site_xy / full_sampling_arr
            site_pixel_int = np.rint(site_pixel).astype(int)
            crop_corner = (
                int(site_pixel_int[0]) - window_gpts[0] // 2,
                int(site_pixel_int[1]) - window_gpts[1] // 2,
            )

            # Un-wrapped window pixel indices (match wrapped_crop_2d ordering);
            # phases are exactly gpts-periodic so the un-wrapped indices are valid.
            iy = np.arange(crop_corner[0], crop_corner[0] + window_gpts[0])
            ix = np.arange(crop_corner[1], crop_corner[1] + window_gpts[1])

            shift_k = fft_shift_kernel(
                xp.asarray(site_pixel.reshape(1, 2), dtype=get_dtype()), gpts
            )[0]
            H_full = ifft2(tp_k * shift_k)  # (n_T, *gpts), shifted to true site position
            H_crop = wrapped_crop_2d(H_full, crop_corner, window_gpts)
            if s1_reconstructed is not None:
                rows = xp.asarray(iy % gpts[0])
                cols = xp.asarray(ix % gpts[1])
                s1_crop = s1_reconstructed[:, rows[:, None], cols[None, :]]
            elif partitions_s1 is not None and s1_bp is not None:
                # Focal back-prop path: reconstruct at the centroid plane on a
                # window padded by the Fresnel reach, then forward-propagate the
                # reconstruction to the ionization plane and crop to the window.
                py, iny = pad_window(
                    crop_corner[0], window_gpts[0], fb_margin, gpts[0]
                )
                px, inx = pad_window(
                    crop_corner[1], window_gpts[1], fb_margin, gpts[1]
                )
                s1_par_pad = wrapped_crop_2d(
                    s1_bp, (int(py[0]), int(px[0])), (len(py), len(px))
                )
                recon_pad = windowed_reconstruct(
                    s1_par_pad, w1, k_par1, wave_vectors_np, py, px,
                    extent, gpts, mag_preserve=mag_preserve, geometry=geometry1,
                )  # (n_k, Py, Px) at the centroid plane
                recon_pad = ifft2(fft2(recon_pad) * fwd_kernel)
                s1_crop = recon_pad[:, iny][:, :, inx]  # (n_k, wh, ww)
            elif partitions_s1 is not None:
                s1_par_crop = wrapped_crop_2d(s_waves.array, crop_corner, window_gpts)
                s1_crop = windowed_reconstruct(
                    s1_par_crop, w1, k_par1, wave_vectors_np, iy, ix,
                    extent, gpts, mag_preserve=mag_preserve, geometry=geometry1,
                )  # (n_k, wh, ww)
            else:
                s1_crop = wrapped_crop_2d(s_waves.array, crop_corner, window_gpts)

            if double_channel:
                if s2_reconstructed is not None:
                    rows = xp.asarray(iy % gpts[0])
                    cols = xp.asarray(ix % gpts[1])
                    S2_crop = s2_reconstructed[:, rows[:, None], cols[None, :]]
                elif partitions_s2 is not None:
                    s2_par_crop = wrapped_crop_2d(s2_full, crop_corner, window_gpts)
                    if s2_phase is not None:
                        s2_par_crop = s2_par_crop * s2_parent_phase
                    S2_crop = windowed_reconstruct(
                        s2_par_crop, w2, k_par2, k_s2, iy, ix,
                        extent, gpts, mag_preserve=mag_preserve, geometry=geometry2,
                    )  # (n_s2, wh, ww)
                    if s2_phase is not None:
                        S2_crop *= s2_phase[:, None, None]
                        # The first adjoint propagation annihilates these output
                        # columns, even when its slice has zero thickness.
                        S2_crop *= s2_support[:, None, None]
                else:
                    S2_crop = wrapped_crop_2d(s2_full, crop_corner, window_gpts)
                a = eels_contract.contract_eels(
                    S2_crop, H_crop, s1_crop, coeff_masked,
                    n_pix * s2_detector_scale,
                    order=eels_contract._EELS_CONTRACT_ORDER,
                )
                # Scatter a_q onto the full reciprocal grid (zeros outside the S2
                # set); the detector then integrates |a_q|^2 over its aperture.
                recip_full = xp.zeros(
                    (n_T, a.shape[-1]) + tuple(gpts), dtype=complex_dtype
                )
                recip_full[:, :, xp.asarray(s2_rows), xp.asarray(s2_cols)] = (
                    xp.moveaxis(a, -1, 1)  # (n_T, n_masked, n_s2)
                )
            else:
                HS1 = H_crop[:, None] * s1_crop[None, :]
                # Match the real-space driver's cell-sized scattered field,
                # embedding a smaller transition-potential crop before its FFT.
                if tuple(window_gpts) != tuple(cell_gpts):
                    field = xp.zeros(
                        HS1.shape[:-2] + tuple(cell_gpts), dtype=HS1.dtype
                    )
                    oy = (cell_gpts[0] - window_gpts[0]) // 2
                    ox = (cell_gpts[1] - window_gpts[1]) // 2
                    field[..., oy:oy + window_gpts[0], ox:ox + window_gpts[1]] = HS1
                else:
                    field = HS1
                SHn0 = fft2(field)  # (n_T, n_k, *cell_gpts)
                recip_full = xp.tensordot(
                    coeff_masked, SHn0, axes=[1, 1]
                )  # (n_masked, n_T, *cell_gpts)
                # (n_T, n_masked, *cell_gpts)
                recip_full = xp.moveaxis(recip_full, 0, 1)

            _detect_and_accumulate(recip_full, mask)

    if len(measurements) == 1:
        return measurements[0]
    return measurements


def effective_ionization_multislice_and_detect(
    waves: Waves,
    potential: BasePotential,
    transition_potential: TransitionPotential | TransitionPotentialArray,
    detectors: list[IonizationDetector] | None = None,
    sites: SliceIndexedAtoms | Atoms | None = None,
    algorithm=None,
    pbar: bool = False,
) -> list[BaseMeasurements]:
    r"""
    Ionisation probability accumulated through an ordinary elastic multislice.

    Rather than scattering the wave function at every site and propagating the
    result, this integrates the intensity against the effective local ionisation
    potential :math:`\mu(r)` slice by slice. For a measurement that collects all
    scattering angles -- X-ray emission -- the two are equivalent, because the
    elastic propagation of the ejected-state wave is unitary and cannot change
    the total count. See
    :meth:`TransitionPotentialArray.effective_ionization_potential`.

    Building mu costs one FFT per site per final state in each slice, but it is
    independent of the probe position, so it is paid once per slice for the whole
    scan rather than once per position. Detection itself is then a single
    elementwise product per slice. There are no scattered waves to propagate.

    Parameters
    ----------
    waves : Waves
        The incident wave functions.
    potential : BasePotential
        The elastic potential.
    transition_potential : TransitionPotential or TransitionPotentialArray
        Transition potential of the ionised subshell. Use an
        :class:`EnergyIntegral` for ``epsilon`` to obtain an edge-integrated
        result.
    detectors : list of IonizationDetector, optional
        Accumulators to fill. One is created if not given. Any other detector
        type is rejected, since this driver never forms scattered waves.
    sites : SliceIndexedAtoms or Atoms, optional
        The ionised atoms. Taken from the potential if not given.
    algorithm : FourierMultislice or RealSpaceMultislice, optional
        Multislice operator. Default is ``FourierMultislice()``.
    pbar : bool, optional
        Show a progress bar. Default is False.

    Returns
    -------
    measurements : list of BaseMeasurements
        One per detector: the ionisation probability per incident electron,
        resolved over the exit planes of the potential.
    """
    from abtem.multislice import (
        FourierMultislice,
        FreeSpacePropagator,
        LaplaceOperator,
        RealSpaceMultislice,
        _generate_potential_configurations,
        _potential_ensemble_shape_and_metadata,
        _validate_potential_ensemble_indices,
        allocate_multislice_measurements,
        conventional_multislice_step,
        realspace_multislice_step,
    )
    from abtem.antialias import AntialiasAperture

    if algorithm is None:
        algorithm = FourierMultislice()

    waves = waves.ensure_real_space()

    if isinstance(algorithm, FourierMultislice):
        antialias_aperture = AntialiasAperture()
        propagator = FreeSpacePropagator()

        def multislice_step(waves, potential_slice):
            return conventional_multislice_step(
                waves,
                potential_slice=potential_slice,
                antialias_aperture=antialias_aperture,
                propagator=propagator,
                conjugate=algorithm.conjugate,
                transpose=algorithm.transpose,
                order=algorithm.order,
            )

    else:
        laplace_operator = LaplaceOperator(algorithm.derivative_accuracy)

        def multislice_step(waves, potential_slice):
            return realspace_multislice_step(
                waves,
                potential_slice=potential_slice,
                next_slice=None,
                laplace=laplace_operator,
                max_terms=algorithm.max_terms,
                order=algorithm.order,
                fully_corrected=algorithm.expansion_scope == "full",
            )

    transition_potential.grid.match(waves)
    transition_potential.accelerator.match(waves)

    if isinstance(transition_potential, TransitionPotential):
        transition_potential = transition_potential.build()

    transition_potential = transition_potential.copy_to_device(waves.device)

    # With sites=None, each configuration of a frozen-phonon ensemble ionises
    # its own displaced atoms (abTEM issue #581), as in
    # transition_potential_multislice_and_detect.
    sites = _resolve_scattering_sites(potential, sites)

    if isinstance(sites, _SitesPerConfiguration):
        if sites.shape != tuple(potential.ensemble_shape):
            raise RuntimeError(
                f"scattering sites for an ensemble of shape {sites.shape} given "
                f"for a potential ensemble of shape {potential.ensemble_shape}"
            )
        all_sites = sites.configurations()
    else:
        all_sites = [sites]

    if not all(np.any(s.atoms.numbers == transition_potential.Z) for s in all_sites):
        raise RuntimeError(
            "No scattering sites matching transition potential for element "
            f"{transition_potential.Z}"
        )

    if detectors is None:
        detectors = [IonizationDetector()]

    if not all(isinstance(detector, IonizationDetector) for detector in detectors):
        raise RuntimeError(
            "the effective-potential driver forms no scattered waves, so it "
            "only accepts IonizationDetector; use "
            "transition_potential_multislice for angle-resolved detectors"
        )

    # mu is set on the detectors slice by slice below; work on copies, so that
    # the caller's detectors are not left weighting by the last slice's mu (a
    # detector reused on scattered waves would then be silently wrong).
    detectors = [detector.copy() for detector in detectors]

    (
        extra_ensemble_axes_shape,
        extra_ensemble_axes_metadata,
    ) = _potential_ensemble_shape_and_metadata(potential)

    measurements = allocate_multislice_measurements(
        waves,
        detectors,
        extra_ensemble_axes_shape,
        extra_ensemble_axes_metadata,
    )

    tqdm_pbar = TqdmWrapper(
        enabled=pbar,
        total=int(potential.num_slices * potential.num_configurations),
        leave=False,
        desc="ionisation multislice",
    )

    waves_input = waves.copy()

    for potential_index, configuration in _generate_potential_configurations(
        potential
    ):
        waves = waves_input.copy()

        if isinstance(sites, _SitesPerConfiguration):
            configuration_sites = sites.configuration(potential_index)
        else:
            configuration_sites = sites

        # These are elastic waves, so they carry no edge identity of their own.
        waves.metadata.update(transition_potential.metadata)

        # Running total of the ionisation probability with depth. The entrance
        # exit plane, if present, sees no material and stays zero.
        running = None

        # The entrance exit plane at t = 0 stays zero; measurements are
        # allocated zeroed, so there is nothing to write there.
        exit_plane_index = 0
        depth = 0.0
        for slice_index, potential_slice in enumerate(
            configuration.generate_slices()
        ):
            waves = multislice_step(waves, potential_slice)
            tqdm_pbar.update_if_exists(1)

            depth += potential_slice.axes_metadata[0].values[0]
            waves.metadata.update(transition_potential.metadata)
            waves.metadata["depth"] = depth

            sites_slice = configuration_sites.get_atoms_in_slices(
                slice_index, atomic_number=transition_potential.Z
            )

            if len(sites_slice) > 0:
                mu = transition_potential.effective_ionization_potential(sites_slice)
                contributions = []
                for detector in detectors:
                    detector.mu = mu
                    contributions.append(detector.detect(waves).array)
                running = (
                    contributions
                    if running is None
                    else [a + b for a, b in zip(running, contributions)]
                )

            if slice_index in potential.exit_planes:
                exit_plane_index = potential.exit_planes.index(slice_index)
                index = _validate_potential_ensemble_indices(
                    potential_index, exit_plane_index, potential
                )
                if running is not None:
                    for measurement, value in zip(measurements, running):
                        measurement.array[index] = value

    tqdm_pbar.close_if_exists()

    return measurements


def _ionization_window_gpts(
    mu: np.ndarray, tolerance: float = 1e-3
) -> tuple[int, int]:
    """
    Smallest window around the origin holding all but ``tolerance`` of ``mu``.

    The effective ionisation potential is localised on the atom, so the
    ``S^dagger diag(mu) S`` integral only needs a window around each site rather
    than the whole grid. Sizing it from the potential itself keeps the choice
    honest: a window that clips ``mu`` would silently lose signal.
    """
    centred = np.fft.fftshift(asnumpy(mu))
    total = centred.sum()
    if total <= 0.0:
        return tuple(int(n) for n in centred.shape)  # type: ignore[return-value]

    centre = (centred.shape[0] // 2, centred.shape[1] // 2)
    limit = min(*centre)

    for half in range(1, limit + 1):
        window = centred[
            centre[0] - half : centre[0] + half,
            centre[1] - half : centre[1] + half,
        ]
        if window.sum() >= (1.0 - tolerance) * total:
            size = 2 * half
            return (
                min(size, centred.shape[0]),
                min(size, centred.shape[1]),
            )

    return tuple(int(n) for n in centred.shape)  # type: ignore[return-value]


def prism_effective_ionization_scan(
    s_matrix,
    transition_potentials,
    scan=None,
    detectors=None,
    sites: SliceIndexedAtoms | Atoms | None = None,
    inelastic_crop: float | tuple[float, float] | None = None,
) -> list[BaseMeasurements]:
    r"""
    PRISM ionisation scan using the effective local ionisation potential.

    For an angle-unrestricted measurement the signal at probe position
    :math:`\mathbf{r}_p` is

    .. math::
        I(\mathbf{r}_p) = \int |\psi_p(\mathbf{r})|^2 \mu(\mathbf{r})\,d\mathbf{r},
        \qquad
        \psi_p = \sum_k c_k(\mathbf{r}_p)\, S_k ,

    so writing :math:`M_{kk'} = \int S_k^* \mu S_{k'}` gives
    :math:`I(\mathbf{r}_p) = c_p^\dagger M c_p`. The matrix :math:`M` is
    independent of the probe position: it is accumulated slice by slice as the
    S-matrix propagates, and the scan is then a single quadratic form per
    position.

    This is the PRISM counterpart of
    :func:`effective_ionization_multislice_and_detect`, and inherits the same
    property that no scattered waves are formed and double channelling is exact
    rather than approximated.

    Parameters
    ----------
    s_matrix : SMatrix
        The scattering matrix.
    transition_potentials : BaseTransitionPotential
        Transition potential of the ionised subshell. A single potential only,
        matching the other PRISM-EELS drivers.
    scan : BaseScan or array of xy-positions, optional
        Probe positions.
    detectors : list of IonizationDetector, optional
        Ignored apart from their count; the signal is angle-integrated by
        construction. One accumulator is used if not given.
    sites : SliceIndexedAtoms or Atoms, optional
        The ionised atoms. Taken from the potential if not given.
    inelastic_crop : float or tuple of float, optional
        Real-space side length [Angstrom] of the window around each site used
        for the ``S^dagger diag(mu) S`` integral, matching the parameter of the
        same name on :meth:`~abtem.SMatrix.transition_potential_scan`. If not
        given, it is chosen automatically as the smallest window holding all but
        0.1 % of the effective ionisation potential, which for a real transition
        potential is a few Angstrom. Values exceeding the cell are clamped.

    Returns
    -------
    measurements : list of BaseMeasurements
        Ionisation probability per incident electron over the scan, resolved
        over the exit planes of the potential.

    Notes
    -----
    **Interpolation.** With interpolation the PRISM wave function is periodic
    with period ``window_extent``, so a probe illuminates only the sites inside
    its own window; the copies elsewhere are aliasing artifacts. Integrating
    :math:`\mu` over the whole cell would count every copy against every site,
    which overshoots by more than an order of magnitude. The driver therefore
    builds one matrix per site and applies it only to the probes whose window
    contains that site. At interpolation 1 the window is the whole cell, every
    site counts, and the cheaper single-matrix path is used instead.

    Building :math:`M` costs ``n_k**2`` times the grid size per slice, times the
    number of sites when interpolating. That is
    cheap when the number of beams is modest, which is the regime PRISM is used
    in, but it does grow quadratically with the number of beams; restricting the
    integral to windows around the sites, as the scattered-wave PRISM drivers
    already do, would remove the dependence on the full grid.
    """
    from abtem.multislice import (
        _potential_ensemble_shape_and_metadata,
        _validate_potential_ensemble_indices,
        allocate_multislice_measurements,
        conventional_multislice_step,
    )
    from abtem.waves import Waves

    interpolation = tuple(np.atleast_1d(s_matrix.interpolation).tolist())
    ctx = _prism_eels_common_setup(
        s_matrix, transition_potentials, scan, detectors, sites
    )

    xp = ctx.xp
    transition_potential = ctx.transition_potential
    potential = ctx.potential
    scan = ctx.scan

    if detectors is None:
        detectors = [IonizationDetector()]
    elif not isinstance(detectors, list):
        detectors = [detectors]

    if not all(isinstance(detector, IonizationDetector) for detector in detectors):
        raise RuntimeError(
            "the effective-potential PRISM driver forms no scattered waves, so "
            "it only accepts IonizationDetector; use "
            "SMatrix.transition_potential_scan for angle-resolved detectors"
        )

    def _step(waves, transmission):
        return conventional_multislice_step(
            waves,
            potential_slice=transmission,
            propagator=ctx.propagator,
            antialias_aperture=ctx.antialias_aperture,
        )

    (
        extra_ensemble_axes_shape,
        extra_ensemble_axes_metadata,
    ) = _potential_ensemble_shape_and_metadata(potential)

    dummy_scan_waves = Waves(
        xp.zeros(scan.shape + tuple(ctx.gpts), dtype=ctx.complex_dtype),
        energy=ctx.energy,
        extent=ctx.extent,
        ensemble_axes_metadata=scan.ensemble_axes_metadata,
    )
    measurements = allocate_multislice_measurements(
        dummy_scan_waves,
        detectors,
        extra_ensemble_axes_shape,
        extra_ensemble_axes_metadata,
    )

    coefficients = ctx.coefficients  # (n_positions, n_k)
    n_k = ctx.n_k

    s_waves = ctx.s_waves

    # One accumulator per detector, because the photon yield is applied per
    # slice: an XrayDetector modelling self-absorption weights each depth
    # differently, so the depth cannot be summed over first.
    m_matrices = [
        xp.zeros((n_k, n_k), dtype=ctx.complex_dtype) for _ in detectors
    ]

    # With interpolation the PRISM wave function is periodic with period
    # window_extent, so a probe illuminates only the sites inside its own
    # window; the copies elsewhere are aliasing artifacts. Integrating mu over
    # the whole cell would count every copy against every site. At
    # interpolation 1 the window is the whole cell and every site counts, which
    # is the cheap branch below.
    windowed = any(factor != 1 for factor in interpolation)
    positions_np = asnumpy(ctx.positions)
    window_extent = np.asarray(s_matrix.window_extent, dtype=float)
    cell_extent = np.asarray(ctx.extent, dtype=float)
    runnings = [
        xp.zeros(len(positions_np), dtype=get_dtype(complex=False))
        for _ in detectors
    ]

    def _positions_illuminating(site_xy: np.ndarray) -> np.ndarray:
        # Signed separation wrapped into [-cell/2, cell/2), then a half-open
        # window so a site sitting on a boundary belongs to exactly one probe
        # replica rather than to both.
        separation = positions_np - site_xy[None, :]
        separation = (
            separation + cell_extent[None, :] / 2
        ) % cell_extent[None, :] - cell_extent[None, :] / 2
        half = window_extent[None, :] / 2
        return np.all((separation >= -half) & (separation < half), axis=1)

    def _quadratic_form(matrix, c):
        return xp.einsum("pk,kl,pl->p", c.conj(), matrix, c).real

    def _record(exit_plane_index):
        index = _validate_potential_ensemble_indices(
            (0,) * len(potential.ensemble_shape), exit_plane_index, potential
        )

        for i, measurement in enumerate(measurements):
            # I(p) = c_p^dagger M c_p, real by construction since M is Hermitian.
            values = runnings[i] if windowed else _quadratic_form(
                m_matrices[i], coefficients
            )
            # Match IonizationDetector, which reports a fraction of the incident
            # intensity by scaling the grid sum by prod(gpts). The quadratic
            # form is a bare grid sum, so it needs the same factor.
            #
            # Interpolation replicates the wave function across the cell, and
            # the reduction normalises each replica to unit intensity, so the
            # cell carries prod(interpolation) times the intensity of one probe.
            # Divide it back out to report per incident electron.
            values = values * np.prod(ctx.gpts) / np.prod(interpolation)
            measurement.array[index] = asnumpy(values).reshape(scan.shape)

    exit_planes = potential.exit_planes
    if exit_planes[0] == -1:
        # Nothing traversed yet, so no ionisation; the array is already zeroed.
        pass

    from abtem.prism.utils import wrapped_crop_2d

    sampling = ctx.transition_potential.sampling

    # Size the window from the effective potential itself, unless the caller
    # pins it with inelastic_crop (same parameter, units and clamping as
    # SMatrix.transition_potential_scan).
    if inelastic_crop is None:
        window_gpts = _ionization_window_gpts(
            transition_potential.effective_ionization_potential()
        )
    else:
        from abtem.core.utils import safe_ceiling_int

        if np.isscalar(inelastic_crop):
            inelastic_crop = (inelastic_crop, inelastic_crop)
        requested = (
            safe_ceiling_int(inelastic_crop[0] / sampling[0]),
            safe_ceiling_int(inelastic_crop[1] / sampling[1]),
        )
        window_gpts = (
            min(requested[0], int(ctx.gpts[0])),
            min(requested[1], int(ctx.gpts[1])),
        )
        if requested != window_gpts:
            warnings.warn(
                f"inelastic_crop {tuple(inelastic_crop)} A exceeds the PRISM "
                f"cell; clamped to {tuple(ctx.extent)} A",
                RuntimeWarning,
                stacklevel=2,
            )

    slice_thicknesses = potential.slice_thickness
    depth = 0.0

    for slice_index, transmission in enumerate(ctx.transmissions):
        s_waves = _step(s_waves, transmission)
        depth += float(slice_thicknesses[slice_index])

        edge = {**transition_potential.metadata, "depth": depth}
        yields = [detector._photon_yield(edge) for detector in detectors]

        sites_slice = ctx.sites.get_atoms_in_slices(
            slice_index, atomic_number=ctx.Z
        )

        # Cropping trades one full-grid matmul for one per site. When the
        # window was chosen automatically it is purely a performance knob, so
        # fall back to the batched full-grid path whenever that is cheaper. A
        # window the caller pinned with inelastic_crop is an accuracy choice,
        # matching SMatrix.transition_potential_scan, and is always honoured.
        batched = (
            not windowed
            and inelastic_crop is None
            and len(sites_slice) * np.prod(window_gpts) >= np.prod(ctx.gpts)
        )

        if batched and len(sites_slice) > 0:
            mu = transition_potential.effective_ionization_potential(sites_slice)
            flat = s_waves.array.reshape(n_k, -1)
            matrix = (flat.conj() * mu.reshape(1, -1)) @ flat.T
            for i, photon_yield in enumerate(yields):
                m_matrices[i] += photon_yield * matrix
            sites_slice = []

        for atom in sites_slice:
            site_xy = np.asarray(atom.position[:2], dtype=float)

            illuminated = None
            if windowed:
                illuminated = _positions_illuminating(site_xy)
                if not illuminated.any():
                    continue

            mu = transition_potential.effective_ionization_potential(site_xy[None])

            # Restrict S^dagger diag(mu) S to a window around the site. mu is
            # localised on the atom, so this is exact to the window tolerance
            # and turns the grid size in the n_k^2 matmul into the window size.
            site_pixel = np.rint(site_xy / np.asarray(sampling)).astype(int)
            corner = (
                int(site_pixel[0]) - window_gpts[0] // 2,
                int(site_pixel[1]) - window_gpts[1] // 2,
            )
            mu_crop = wrapped_crop_2d(mu, corner, window_gpts)
            s_crop = wrapped_crop_2d(s_waves.array, corner, window_gpts)

            flat = s_crop.reshape(n_k, -1)
            site_matrix = (flat.conj() * mu_crop.reshape(1, -1)) @ flat.T

            if not windowed:
                # Every probe sees this site.
                for i, photon_yield in enumerate(yields):
                    m_matrices[i] += photon_yield * site_matrix
            else:
                contribution = _quadratic_form(
                    site_matrix, coefficients[illuminated]
                )
                for i, photon_yield in enumerate(yields):
                    runnings[i][illuminated] += photon_yield * contribution

        if slice_index in exit_planes:
            _record(exit_planes.index(slice_index))

    return measurements
