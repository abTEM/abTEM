"""Electron channelling contrast images (ECCI) from multislice.

A probe, tilted to a channelling condition, is scanned over the specimen; at
each position the backscattered yield is that of :class:`~abtem.ebsd.ECP`, with
the probe in place of the plane waves.

The yield is relative to the same probe in a specimen that does not scatter.
For a plane wave that is the normalization of :class:`~abtem.ebsd.ECP`; for a
probe it is local, so it does not depend on atoms out of the probe's reach,
such as those at the edges of a window cut from a larger model. In a perfect
crystal, averaged over positions, the yield is the ECP of the probe's cone,
weighted by the aperture.
"""

from __future__ import annotations

import numbers
from typing import Optional, Sequence

import dask.array as da
import numpy as np
from ase import Atoms

from abtem.array import _mark_device_work, validate_lazy
from abtem.core.axes import PositionsAxis
from abtem.core.backend import asnumpy, get_array_module, validate_device
from abtem.core.chunks import chunk_ranges, validate_chunks
from abtem.core.diagnostics import TqdmWrapper
from abtem.core.fft import fft2
from abtem.core.utils import CopyMixin, EqualityMixin, get_dtype
from abtem.distributions import BaseDistribution
from abtem.ebsd import reciprocity
from abtem.ebsd.reciprocity import (
    DepthWeight,
    _collect_emission,
    _depth_weights,
    _potential_configurations,
    _slice_centres,
    _validate_algorithm,
)
from abtem.ebsd.sampling import _warn_if_undersampled
from abtem.measurements import (
    Images,
    MeasurementsEnsemble,
    RealSpaceLineProfiles,
    _increasing_scan_index,
    _scan_axes,
    _scan_sampling,
)
from abtem.multislice import FourierMultislice, FreeSpacePropagator
from abtem.potentials.iam import BasePotential, validate_potential
from abtem.scan import BaseScan, CustomScan, GridScan, validate_scan
from abtem.waves import Probe, Waves, reduce_ensemble

__all__ = ["ECCI"]


def _positions_axis(waves: Waves) -> int:
    """The ensemble axis of the probe positions of waves built for a CustomScan."""
    for i, axis in enumerate(waves.ensemble_axes_metadata):
        if isinstance(axis, PositionsAxis):
            return i
    raise RuntimeError("the probes have no axis of positions")


def _members_and_positions(waves: Waves) -> tuple[np.ndarray, np.ndarray]:
    """For each wave, in order, its member of the probe's ensemble and position."""
    shape = waves.ensemble_shape
    p = _positions_axis(waves)
    grid = np.indices(shape).reshape(len(shape), -1)
    other = [i for i in range(len(shape)) if i != p]
    if other:
        members = np.ravel_multi_index(tuple(grid[other]), [shape[i] for i in other])
    else:
        members = np.zeros(grid.shape[1], dtype=int)
    return members, grid[p]


class _FreeProbeReference:
    """The emission each probe lights in a specimen that does not scatter.

    The intensity of the probe propagated in free space, correlated with the
    emission map and evaluated at each position from the few Fourier
    coefficients it holds, those within twice the probe's cone.
    """

    def __init__(self, free: Waves, members, positions, order, device: str):
        xp = get_array_module(device)
        self._free = free
        self._order = order
        self._propagator = FreeSpacePropagator(paraxial_tilt="expansion")
        self._n_members = (
            int(np.prod(free.ensemble_shape)) if free.ensemble_shape else 1
        )

        gpts, sampling = free.gpts, free.sampling
        kx = np.fft.fftfreq(gpts[0], sampling[0])[:, None]
        ky = np.fft.fftfreq(gpts[1], sampling[1])[None, :]

        # the probes' spatial frequencies, and twice the farthest of them
        spectrum = np.abs(asnumpy(fft2(free.array.reshape((-1,) + tuple(gpts)))))
        spectrum = spectrum.max(axis=0)
        held = spectrum > 1e-6 * spectrum.max()
        k = np.sqrt(kx**2 + ky**2)
        cutoff = 2.0 * k[held].max() + 2.0 / min(free.extent)
        self._mask = xp.asarray(k <= cutoff)

        kx_held = np.broadcast_to(kx, k.shape)[k <= cutoff]
        ky_held = np.broadcast_to(ky, k.shape)[k <= cutoff]
        positions = np.asarray(positions, dtype=float)
        phase = np.exp(
            2j * np.pi * (positions[:, :1] * kx_held + positions[:, 1:] * ky_held)
        )
        self._phase = xp.asarray(phase.astype(get_dtype(complex=True)))
        self._members = xp.asarray(np.asarray(members))
        self._n_pixels = int(np.prod(gpts))

    def __call__(self, emitted, xp, dtype, thickness: float):
        lit = None
        if emitted is not None:
            complex_dtype = get_dtype(complex=True)
            array = self._free.array.reshape((self._n_members,) + emitted.shape[-2:])
            intensity = (array.real * array.real + array.imag * array.imag).astype(
                complex_dtype
            )
            probe = fft2(intensity)[:, self._mask]  # (members, k)
            source = fft2(emitted.astype(complex_dtype))[:, self._mask]  # (sources, k)
            correlation = source[:, None, :] * xp.conj(probe)[None]
            # each wave's member, at its position
            lit = (correlation[:, self._members, :] * self._phase[None]).sum(-1)
            lit = (lit.real / self._n_pixels).astype(dtype)

        # to the plane of the next slice's atoms
        self._free = self._propagator.propagate(
            self._free, thickness, in_place=True, order=self._order
        )
        return lit


def _in_working_precision(waves: Waves, device: str) -> Waves:
    """The waves on the device, in the configured precision: a NumPy float64
    aberration builds complex128 waves."""
    waves = waves.copy_to_device(device)
    waves._replace_array(waves.array.astype(get_dtype(complex=True), copy=False))
    return waves


def _scan_block_yields(
    probe: Probe,
    positions: np.ndarray,
    prepared: tuple,
    weights: np.ndarray,
    depth_tolerance: float,
    order,
    device: str,
    progress: Optional[TqdmWrapper] = None,
) -> np.ndarray:
    """The yields of the probes at a block of positions, ``(members, positions)``."""
    energy = float(probe.energy)
    waves, free = (
        _in_working_precision(probe.build(scan=CustomScan(at), lazy=False), device)
        for at in (positions, np.zeros((1, 2)))
    )
    members, index = _members_and_positions(waves)
    reference = _FreeProbeReference(
        free, members, np.asarray(positions)[index], order, device
    )
    yields = _collect_emission(
        waves,
        prepared,
        weights,
        np.zeros(len(weights), dtype=int),
        n_bins=1,
        depth_tolerance=depth_tolerance,
        order=order,
        energy=energy,
        device=device,
        reference=reference,
        progress=progress,
    )[0, 0]
    # members first, positions last
    yields = yields.reshape(waves.ensemble_shape)
    yields = get_array_module(yields).moveaxis(yields, _positions_axis(waves), -1)
    return asnumpy(yields).reshape(-1, len(positions))


def _scanned_measurement(values, waves: Waves, metadata: dict):
    """One value per probe, in the axis order of `waves`, as abTEM's detectors
    give it: Images for a grid scan, RealSpaceLineProfiles for a line scan and
    an ensemble for positions."""
    source = _scan_axes(waves)
    index = _increasing_scan_index(waves)
    if index is not None:
        values = values[index]

    if not source:
        return MeasurementsEnsemble(
            values,
            ensemble_axes_metadata=list(waves.ensemble_axes_metadata),
            metadata=metadata,
        )

    n = len(waves.ensemble_shape)
    destination = tuple(range(n - len(source), n))
    values = np.moveaxis(values, source, destination)
    ensemble_axes_metadata = [
        m for i, m in enumerate(waves.ensemble_axes_metadata) if i not in source
    ]
    sampling = _scan_sampling(waves)
    if len(source) == 1:
        return RealSpaceLineProfiles(
            values,
            sampling=sampling[-1],
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )
    return Images(
        values,
        sampling=(sampling[-2], sampling[-1]),
        ensemble_axes_metadata=ensemble_axes_metadata,
        metadata=metadata,
    )


class ECCI(CopyMixin, EqualityMixin):
    """Electron channelling contrast images of a slab, by scanning a probe.

    The backscattered yield of the probe at each scan position, collected from
    every atom alike as for :class:`ECP`, relative to the same probe in a
    specimen that does not scatter. The probe's ``tilt`` sets the channelling
    condition.

    Parameters
    ----------
    potential : BasePotential or Atoms
        The specimen, with ``+z`` pointing into it: ``Atoms``,
        :class:`~abtem.FrozenPhonons`, or a :class:`~abtem.Potential` of either,
        whose frozen-phonon configurations are averaged. Use the infinite
        projection, as for :class:`~abtem.ebsd.reciprocity.EBSD`.
    depth_weight : float or array or callable, optional
        How much the electrons backscattered at each depth count, as for
        :class:`EBSD`.
    depth_tolerance : float, optional
        Fraction of the depth weight that may be left uncollected below the
        last slice propagated (default 1e-4).
    device : str, optional
        Device to calculate on, 'cpu' or 'gpu'. Defaults to the abTEM
        configuration.
    algorithm : FourierMultislice, optional
        The multislice algorithm: its order sets the propagator.
    """

    def __init__(
        self,
        potential: BasePotential | Atoms,
        depth_weight: Optional[DepthWeight] = None,
        depth_tolerance: float = 1e-4,
        device: Optional[str] = None,
        algorithm: FourierMultislice = FourierMultislice(),
    ):
        potential = validate_potential(potential)
        frozen_phonons = getattr(potential, "frozen_phonons", None)
        if frozen_phonons is None:
            raise ValueError(
                f"the potential has to be built from atoms (Atoms, FrozenPhonons "
                f"or a Potential of either), since they emit the backscattered "
                f"electrons; a {type(potential).__name__} does not carry its atoms"
            )
        if potential.sampling is not None:
            _warn_if_undersampled(
                frozen_phonons.atoms, max(potential.sampling), "the potential's"
            )

        self._potential = potential
        self._depth_weight = depth_weight
        self._depth_tolerance = float(depth_tolerance)
        self._device = validate_device(device)
        self._algorithm = _validate_algorithm(algorithm)

    @property
    def potential(self) -> BasePotential:
        """The specimen potential."""
        return self._potential

    @property
    def algorithm(self) -> FourierMultislice:
        """The multislice algorithm, which sets the propagator."""
        return self._algorithm

    @property
    def device(self) -> str:
        """Device the calculation runs on."""
        return self._device

    def _validate_probe(self, probe: Probe) -> Probe:
        if not isinstance(probe, Probe):
            raise ValueError(f"the source must be a Probe, got {type(probe).__name__}")
        probe = probe.copy()
        probe.grid.match(self._potential)
        if probe.energy is None or isinstance(probe.energy, BaseDistribution):
            raise ValueError("the probe needs a single energy, that of the beam")
        if not np.isscalar(probe.energy):
            raise ValueError("the probe needs a single energy, that of the beam")
        return probe

    def _position_blocks(self, probe: Probe, n_positions: int, max_batch):
        """Split the positions into batches that fit in memory."""
        gpts = self._potential.gpts
        n_members = int(np.prod(probe.ensemble_shape)) if probe.ensemble_shape else 1
        if isinstance(max_batch, numbers.Integral):
            max_batch = int(max_batch) * 2 * n_members * int(np.prod(gpts))
        chunks = validate_chunks(
            shape=(n_positions, 2 * n_members) + tuple(gpts),
            chunks=("auto", -1, -1, -1),
            max_elements=max_batch,
            dtype=np.dtype(get_dtype(complex=True)),
            device=self._device,
        )
        return list(chunk_ranges(chunks)[0])

    def scan(
        self,
        probe: Probe,
        scan: Optional[BaseScan | Sequence | np.ndarray] = None,
        max_batch: int | str = "auto",
        lazy: Optional[bool] = None,
        pbar: bool = False,
    ) -> Images | RealSpaceLineProfiles | MeasurementsEnsemble:
        """The backscattered yield of the probe at each scan position.

        Parameters
        ----------
        probe : Probe
            The incident beam, at the beam energy; its ``tilt`` sets the
            channelling condition. Its grid is matched to the potential, and its
            ensemble axes, such as a series of convergence angles, are kept.
        scan : BaseScan or array of xy-positions, optional
            Positions of the probe [Å]. Defaults to a grid over the whole
            potential at the probe's Nyquist sampling.
        max_batch : int or str, optional
            Positions propagated at once. 'auto' (default) picks a batch from
            the abTEM chunk-size configuration.
        lazy : bool, optional
            If True, return a measurement backed by a dask graph with one task
            per batch. Defaults to the abTEM configuration.
        pbar : bool, optional
            If True, show a progress bar over the slices.

        Returns
        -------
        images : Images or RealSpaceLineProfiles or MeasurementsEnsemble
            Images for a grid scan, line profiles for a line scan, and an
            ensemble for positions, after the probe's own ensemble axes; those
            marked for averaging, such as a defocus spread, are averaged.
        """
        lazy = validate_lazy(lazy)
        probe = self._validate_probe(probe)
        scan = validate_scan(GridScan() if scan is None else scan, probe)

        # the probes as built for the whole scan, for their axes only
        template = probe.build(scan=scan, lazy=True)
        positions = np.asarray(scan.get_positions()).reshape(-1, 2)
        blocks = self._position_blocks(probe, len(positions), max_batch)

        depths = _slice_centres(self._potential.slice_thickness)
        weights = _depth_weights(
            self._depth_weight, depths, np.array([float(probe.energy)])
        )[0]
        configurations = _potential_configurations(self._potential)
        order = self._algorithm.order
        n_members = int(np.prod(probe.ensemble_shape)) if probe.ensemble_shape else 1

        def arguments(start, stop):
            return dict(
                probe=probe,
                positions=positions[start:stop],
                weights=weights,
                depth_tolerance=self._depth_tolerance,
                order=order,
                device=self._device,
            )

        if lazy:
            import dask

            array = None
            for configuration, configuration_weight in configurations:
                prepared = dask.delayed(reciprocity._prepare, pure=True, nout=2)(
                    configuration, float(probe.energy), None, self._device
                )
                columns = []
                for start, stop in blocks:
                    block = dask.delayed(_scan_block_yields, pure=True)(
                        prepared=prepared, **arguments(start, stop)
                    )
                    column = da.from_delayed(
                        block,
                        shape=(n_members, stop - start),
                        dtype=get_dtype(complex=False),
                    )
                    _mark_device_work(column, self._device)
                    columns.append(column)
                weighted = configuration_weight * da.concatenate(columns, axis=-1)
                array = weighted if array is None else array + weighted
        else:
            array = np.zeros(
                (n_members, len(positions)), dtype=get_dtype(complex=False)
            )
            progress = TqdmWrapper(
                total=len(configurations)
                * len(blocks)
                * len(self._potential.slice_thickness),
                enabled=pbar,
                leave=False,
            )
            try:
                for configuration, configuration_weight in configurations:
                    prepared = reciprocity._prepare(
                        configuration, float(probe.energy), None, self._device
                    )
                    for start, stop in blocks:
                        array[:, start:stop] += (
                            configuration_weight
                            * _scan_block_yields(
                                prepared=prepared,
                                progress=progress,
                                **arguments(start, stop),
                            )
                        )
            finally:
                progress.close_if_exists()

        # members, then the scan, back in the order of the template's axes
        scan_index = list(_scan_axes(template)) or [_positions_axis(template)]
        member_index = [
            i for i in range(len(template.ensemble_shape)) if i not in scan_index
        ]
        array = array.reshape(
            tuple(template.ensemble_shape[i] for i in member_index)
            + tuple(template.ensemble_shape[i] for i in scan_index)
        )
        array = np.moveaxis(
            array,
            tuple(range(len(member_index) + len(scan_index))),
            tuple(member_index + scan_index),
        )

        metadata = {
            "energy": float(probe.energy),
            "label": "backscattered intensity",
            "units": "arb. unit",
            "technique": "ECCI",
        }
        # as Probe.scan: average the axes the probe marks for averaging
        return reduce_ensemble(_scanned_measurement(array, template, metadata))
