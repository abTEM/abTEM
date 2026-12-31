"""EBSD patterns and ECPs calculated directly for one orientation.

Instead of interpolating a reference pattern, the directions the detector
pixels look along, or the beam directions of an ECP, are calculated directly.
For EBSD, an orientation also fixes the direction of the incident beam, so the
atoms can be lit by it.
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence

import dask.array as da
import numpy as np
from ase import Atoms

from abtem.antialias import AntialiasAperture
from abtem.array import _mark_device_work, validate_lazy
from abtem.core.backend import asnumpy, get_array_module
from abtem.core.diagnostics import TqdmWrapper
from abtem.core.utils import CopyMixin, EqualityMixin, get_dtype
from abtem.distributions import BaseDistribution
from abtem.ebsd.detectors import BackscatterDetector
from abtem.ebsd.emission import configuration_atoms
from abtem.ebsd.geometry import EBSDGeometry, ECPGeometry, bunge_rotation
from abtem.ebsd.measurements import (
    EBSDPatternImages,
    ECPPatternImages,
    _detector_to_image,
)
from abtem.ebsd.orientations import (
    _crystal_and_displacements,
    _displaced,
    bulk_block,
    central_origin,
    estimate_repetitions,
    fibonacci_hemisphere,
    rotated_slab,
    zone_axis_rotation,
)
from abtem.ebsd.reciprocity import (
    EBSD,
    ECP,
    DepthWeight,
    _averaged,
    _energy_metadata,
    _potential_configurations,
    _validate_algorithm,
    _validate_backscatter_energy,
)
from abtem.ebsd.reference import fft_friendly_gpts
from abtem.ebsd.sampling import (
    AntialiasLossWarning,
    _warn_if_undersampled,
    potential_sampling,
)
from abtem.inelastic.phonons import FrozenPhonons
from abtem.multislice import (
    FourierMultislice,
    FreeSpacePropagator,
    conventional_multislice_step,
)
from abtem.potentials.iam import Potential
from abtem.scan import BaseScan, CustomScan
from abtem.slicing import SliceIndexedAtoms
from abtem.waves import PlaneWave, Probe

__all__ = ["BaseOrientationPattern", "EBSDDetectorPattern", "ECPPattern"]

# Margin between the incident beam's slab faces and the atoms the patches use [Å]
_INCIDENT_MARGIN = 10.0


def _detector_patch(
    builder: "BaseOrientationPattern",
    block: Atoms,
    slab_axis: np.ndarray,
    local: np.ndarray,
    origin: Optional[np.ndarray],
    gpts: tuple[int, int],
    max_batch_directions: int | str,
    illumination: Optional[np.ndarray],
) -> np.ndarray:
    """Cut one patch's slab and calculate its pixels, eagerly.

    Returns an array of shape ``(sources, len(local))``.
    """
    slab, rotation = rotated_slab(
        block, slab_axis, builder.slab_cell, repetitions=(1, 1, 1), origin=origin
    )

    if illumination is not None:
        illumination = illumination[:, slab.arrays["block_index"]]

    # A coarse sampling is warned about once, by the builder.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AntialiasLossWarning)
        result = builder._engine(
            Potential(
                _displaced(slab, rotation, builder._frozen_phonons),
                gpts=gpts,
                slice_thickness=builder._slice_thickness,
                # Uniform slices: the slab is displaced per configuration, and
                # slices that followed its atoms would differ between them.
                commensurate=False,
                # the whole of each atom in the slice of its centre: in a finite
                # projection, the core above a slice limit acts a slice early and
                # focuses the wave onto its own nucleus
                projection="infinite",
                device=builder._device,
            ),
            BackscatterDetector(directions=local),
            illumination,
        ).build(max_batch_directions=max_batch_directions, lazy=False)

    return np.asarray(result.array).reshape(-1, len(local))


class BaseOrientationPattern(CopyMixin, EqualityMixin):
    """One orientation's pattern, calculated directly, pixel by pixel.

    The tiling of :class:`EBSDDetectorPattern` and :class:`ECPPattern`. A
    pixel's direction ``d`` points away from the sample, so its wave travels
    along ``-d``: for EBSD the reciprocal of the electrons leaving along ``d``,
    for ECP the beam arriving from ``d``. The parameters are those of
    :class:`EBSDDetectorPattern`.
    """

    #: The pattern, recorded as ``metadata["technique"]``.
    _technique: str

    def __init__(
        self,
        atoms: Atoms | FrozenPhonons,
        geometry: EBSDGeometry,
        euler: Sequence[float],
        slab_cell: tuple[float, float, float],
        energy: float,
        n_patches: Optional[int] = 400,
        degrees: bool = True,
        sampling: Optional[float] = None,
        slice_thickness: float = 1.0,
        repetitions: Optional[tuple[int, int, int]] = None,
        origin: Optional[np.ndarray] = None,
        backscatter_energy=None,
        depth_weight: Optional[DepthWeight] = None,
        device: Optional[str] = None,
        algorithm: FourierMultislice = FourierMultislice(),
    ):
        slab_cell = tuple(float(x) for x in slab_cell)
        if len(slab_cell) != 3 or min(slab_cell) <= 0.0:
            raise ValueError(
                f"slab_cell must be three positive lengths [Å], got {slab_cell}"
            )

        euler = np.asarray(euler, dtype=float)
        if euler.shape != (3,):
            raise ValueError(
                f"euler must be one orientation, (phi1, Phi, phi2), got shape "
                f"{euler.shape}; for several, build one pattern per orientation"
            )

        if n_patches is not None and int(n_patches) < 1:
            raise ValueError(f"n_patches must be at least 1, got {n_patches}")

        if energy is None:
            raise ValueError("give the energy of the incident beam [eV]")

        self._atoms, self._frozen_phonons = _crystal_and_displacements(atoms)
        self._geometry = geometry
        self._euler = euler
        self._degrees = bool(degrees)
        self._slab_cell = slab_cell
        self._energy = float(energy)
        self._n_patches = None if n_patches is None else int(n_patches)
        self._slice_thickness = float(slice_thickness)
        self._repetitions = repetitions
        self._origin = origin
        self._backscatter_energy = backscatter_energy
        self._depth_weight = depth_weight
        self._device = device
        self._algorithm = _validate_algorithm(algorithm)

        if sampling is None:
            self._sampling = potential_sampling(self._atoms)
        else:
            self._sampling = float(sampling)
            _warn_if_undersampled(self._atoms, self._sampling, "a")

    @property
    def atoms(self) -> Atoms:
        """The crystal or atomic model, undisplaced."""
        return self._atoms

    @property
    def frozen_phonons(self) -> Optional[FrozenPhonons]:
        """Its thermal displacements, if any."""
        return self._frozen_phonons

    @property
    def geometry(self) -> EBSDGeometry | ECPGeometry:
        """Where the detector is, or the beam directions of an ECP."""
        return self._geometry

    @property
    def euler(self) -> np.ndarray:
        """Bunge Euler angles of the crystal."""
        return self._euler

    @property
    def slab_cell(self) -> tuple[float, float, float]:
        """Dimensions of each slab [Å]."""
        return self._slab_cell

    @property
    def energy(self) -> float:
        """Energy of the incident beam [eV]."""
        return self._energy

    @property
    def n_patches(self) -> Optional[int]:
        """Zone axes tiling each hemisphere, or None for a single slab."""
        return self._n_patches

    @property
    def sampling(self) -> float:
        """Real-space sampling of the potentials [Å]."""
        return self._sampling

    @property
    def directions(self) -> np.ndarray:
        """Each pixel's direction in the crystal frame, of ``geometry.shape + (3,)``.

        Where the pixel looks for EBSD, and the beam direction for ECP.
        """
        return self._geometry.rotated_directions(self._euler, degrees=self._degrees)

    def _assignment(self) -> tuple[np.ndarray, np.ndarray]:
        """The zone axes in use, and which of them each pixel belongs to."""
        directions = self.directions.reshape(-1, 3)

        if self._n_patches is None:
            mean = directions.mean(axis=0)
            return (mean / np.linalg.norm(mean))[None], np.zeros(len(directions), int)

        northern = fibonacci_hemisphere(self._n_patches)
        candidates = np.concatenate([northern, -northern])
        nearest = np.argmax(directions @ candidates.T, axis=1)

        used, owner = np.unique(nearest, return_inverse=True)
        return candidates[used], owner.reshape(-1)

    @property
    def zone_axes(self) -> np.ndarray:
        """The axis of each slab calculated, in the crystal frame, ``(M, 3)``."""
        return self._assignment()[0]

    @property
    def max_angle(self) -> float:
        """Largest angle between any pixel and its own slab's axis [mrad]."""
        axes, owner = self._assignment()
        cosines = np.sum(self.directions.reshape(-1, 3) * axes[owner], axis=1)
        return float(np.arccos(np.clip(cosines.min(), -1.0, 1.0)) * 1e3)

    @property
    def potential_gpts(self) -> tuple[int, int]:
        """Grid the patch potentials are built on, at a size the FFT likes."""
        return fft_friendly_gpts(self._slab_cell[:2], self._sampling)

    def _cut_block(self, cell: tuple[float, float, float]):
        """The block of `cell` every slab is cut from, its atoms tagged, and the
        anchor."""
        repetitions = (
            estimate_repetitions(self._atoms, cell)
            if self._repetitions is None
            else self._repetitions
        )
        block = bulk_block(self._atoms, cell, repetitions)
        block.set_array("block_index", np.arange(len(block)))

        origin = (
            None
            if self._origin is None
            else central_origin(self._atoms, repetitions, self._origin)
        )
        return block, origin

    def _patches(
        self,
        block: Atoms,
        origin: Optional[np.ndarray],
        illumination,
        n_sources: int,
        max_batch_directions: int | str,
        lazy: bool,
        pbar: bool,
    ):
        """Calculate every patch, ``(n_sources, pixels)`` in pixel order."""
        directions = self.directions.reshape(-1, 3)
        axes, owner = self._assignment()
        gpts = self.potential_gpts

        if lazy:
            import dask

            # one node each in the graph, shared by every patch
            block = dask.delayed(block)
            if illumination is not None:
                illumination = dask.delayed(illumination)

        pieces, order = [], []
        progress = TqdmWrapper(total=len(axes), enabled=pbar and not lazy, leave=False)
        try:
            for j, axis in enumerate(axes):
                indices = np.where(owner == j)[0]
                # waves along -d, in a slab cut along them
                slab_axis = -axis
                local = -directions[indices] @ zone_axis_rotation(slab_axis).T
                arguments = dict(
                    slab_axis=slab_axis,
                    local=local,
                    origin=origin,
                    gpts=gpts,
                    max_batch_directions=max_batch_directions,
                    illumination=illumination,
                )
                if lazy:
                    task = dask.delayed(_detector_patch, pure=True)(
                        self, block, **arguments
                    )
                    piece = da.from_delayed(
                        task,
                        shape=(n_sources, len(indices)),
                        dtype=get_dtype(complex=False),
                    )
                    _mark_device_work(piece, self._device)
                    pieces.append(piece)
                else:
                    pieces.append(_detector_patch(self, block, **arguments))
                order.append(indices)
                progress.update_if_exists(1)
        finally:
            progress.close_if_exists()

        # back from patch order to pixel order
        inverse = np.argsort(np.concatenate(order))
        array = (
            da.concatenate(pieces, axis=-1) if lazy else np.concatenate(pieces, axis=-1)
        )
        array = array[..., inverse]

        if isinstance(array, da.core.Array):
            # the base axes have to be one chunk
            array = array.rechunk(array.chunks[:-1] + (-1,))
        return array


class EBSDDetectorPattern(BaseOrientationPattern):
    """One orientation's EBSD pattern on a detector, calculated by reciprocity.

    Takes the same detector geometry and Euler angles as
    :meth:`~abtem.ebsd.measurements.SphericalPattern.project`, and returns the
    same kind of image, but calculates each pixel's direction directly.

    The pixels are tiled into patches as a reference pattern tiles the
    hemisphere: each pixel belongs to its nearest of ``n_patches`` zone axes
    and is calculated in a slab cut along it. Pixels looking into the southern
    hemisphere are calculated in patches of their own.

    :meth:`build` lights every atom alike, which gives the reference pattern at
    those pixels. :meth:`scan` lights them with an incident
    :class:`~abtem.PlaneWave` or :class:`~abtem.Probe`, which can be scanned.

    Parameters
    ----------
    atoms : ase.Atoms or FrozenPhonons
        The crystal's unit cell, or an atomic model of the specimen, in its own
        frame. Give :class:`~abtem.FrozenPhonons` for thermal vibrations; every
        slab, including the incident beam's, is then averaged over the
        configurations.
    geometry : EBSDGeometry
        The detector geometry, in EMsoft's conventions. The incident beam comes
        in along the microscope axis, at `geometry.sample_tilt` to the sample
        normal.
    euler : sequence of three float
        Bunge Euler angles ``(phi1, Phi, phi2)`` of the crystal.
    slab_cell : tuple of three float
        Dimensions of each slab [Å]; the third entry is the thickness along the
        slab's axis. See :class:`~abtem.ebsd.reference.EBSDReferencePattern`.
    energy : float
        Energy of the incident beam [eV].
    n_patches : int or None, optional
        Zone axes tiling each hemisphere, as for a reference pattern (default
        400). Only the patches the pixels fall in are calculated. If None,
        every pixel is calculated in one slab along the mean pixel direction,
        which is cheaper but less accurate at the edges of a wide detector.
    degrees : bool, optional
        If True (default), `euler` is in degrees.
    sampling : float, optional
        Real-space sampling of the potentials [Å]. Defaults to
        :func:`~abtem.ebsd.sampling.potential_sampling` for `atoms`.
    slice_thickness : float, optional
        Multislice slice thickness [Å] (default 1.0). Each atom acts in the
        slice of its centre, which converges the yield to about 0.3% at 1 Å
        for thermally displaced atoms; a static crystal of heavy atoms needs
        0.5 Å or less (Cu: 6% low at 1 Å, 2% at 0.5 Å).
    repetitions : tuple of three int, optional
        Repetitions of `atoms` in the block every slab is cut from; see
        :func:`~abtem.ebsd.orientations.rotated_slab`.
    origin : np.ndarray, optional
        Point of `atoms` at the centre of every slab, including the incident
        beam's.
    backscatter_energy : float or sequence of float or BaseDistribution, optional
        Energies of the backscattered electrons [eV]; several add a leading
        :class:`~abtem.core.axes.BackscatterEnergyAxis`, or are averaged over
        when a distribution asks for it. See
        :class:`~abtem.ebsd.reciprocity.EBSD`.
    depth_weight, device, algorithm :
        Passed to :class:`~abtem.ebsd.reciprocity.EBSD`.
    """

    _technique = "EBSD"

    @property
    def beam_direction(self) -> np.ndarray:
        """The direction the incident beam travels, in the crystal frame.

        In the sample frame it is ``(sin σ, 0, -cos σ)`` for a sample tilt σ.
        """
        tilt = np.radians(self._geometry.sample_tilt)
        beam = np.array([np.sin(tilt), 0.0, -np.cos(tilt)])
        return bunge_rotation(self._euler, degrees=self._degrees) @ beam

    @property
    def incident_cell(self) -> tuple[float, float, float]:
        """The slab the incident beam is sent through [Å].

        Large enough to hold every patch's slab, at any orientation, with a
        margin to its own faces.
        """
        diagonal = float(np.linalg.norm(self._slab_cell))
        width = diagonal + 2.0 * _INCIDENT_MARGIN
        return (width, width, diagonal)

    def _block_and_origin(self, lit: bool = False):
        """The block every slab is cut from, its atoms tagged, and the anchor.

        A block lit by an incident beam also holds the beam's slab.
        """
        return self._cut_block(self.incident_cell if lit else self._slab_cell)

    def _engine(self, potential, detector: BackscatterDetector, illumination) -> EBSD:
        return EBSD(
            potential,
            detector,
            energy=self._energy,
            illumination=illumination,
            depth_weight=self._depth_weight,
            backscatter_energy=self._backscatter_energy,
            device=self._device,
            algorithm=self._algorithm,
        )

    def _illumination(
        self, source: PlaneWave | Probe, block: Atoms, origin, scan
    ) -> np.ndarray:
        """How brightly `source` lights every atom of the block.

        Returns an array of shape ``(sources, block atoms)``, one row per member
        of the source's ensemble and probe position, normalized to a mean of one
        within each slice, and the ensemble axes and shape of the sources.
        """
        xp = get_array_module(self._device)
        # x along the sample's tilt axis, its y, and y down the slope, whatever
        # the orientation: the frame of the probe's positions, tilt and
        # aberrations
        slab, rotation = rotated_slab(
            block,
            self.beam_direction,
            self.incident_cell,
            repetitions=(1, 1, 1),
            origin=origin,
            x_axis=bunge_rotation(self._euler, degrees=self._degrees) @ [0.0, 1.0, 0.0],
        )

        potential = Potential(
            _displaced(slab, rotation, self._frozen_phonons),
            gpts=fft_friendly_gpts(self.incident_cell[:2], self._sampling),
            slice_thickness=self._slice_thickness,
            # uniform slices, as for the slabs of the patches
            commensurate=False,
            projection="infinite",
            device=self._device,
        )

        wave = source.copy()
        wave.grid.match(potential)
        if isinstance(wave, Probe):
            incident = wave.build(scan=scan, lazy=False)
        else:
            incident = wave.build(lazy=False)
        incident = incident.copy_to_device(self._device)
        shape = incident.shape[:-2]
        axes = list(incident.ensemble_axes_metadata)
        n_sources = int(np.prod(shape)) if shape else 1

        sampling = np.array(potential.sampling)
        # as the reciprocity waves: a paraxial order expands a tilted beam as a whole
        propagator = FreeSpacePropagator(paraxial_tilt="expansion")
        aperture = AntialiasAperture()

        from scipy.ndimage import map_coordinates  # type: ignore[import-untyped]

        # averaged over the configurations, each lighting its displaced atoms
        lit = np.zeros((n_sources, len(block)))
        for configuration, weight in _potential_configurations(potential):
            sliced = SliceIndexedAtoms(
                configuration_atoms(configuration), configuration.slice_thickness
            )
            beam = incident.copy()

            for index, potential_slice in enumerate(configuration.generate_slices()):
                potential_slice = potential_slice.copy_to_device(self._device)

                # the beam arriving at the slice, as in EBSD
                atoms = sliced.get_atoms_in_slices(index)
                if len(atoms) > 0:
                    intensity = asnumpy(
                        xp.abs(beam.array.reshape((-1,) + beam.shape[-2:])) ** 2
                    )
                    coordinates = (atoms.positions[:, :2] / sampling).T

                    for i, image in enumerate(intensity):
                        values = map_coordinates(
                            image, coordinates, order=1, mode="grid-wrap"
                        )
                        lit[i, atoms.arrays["block_index"]] += (
                            weight * values / values.mean()
                        )

                transmission = aperture.bandlimit(
                    potential_slice.transmission_function(energy=self._energy),
                    in_place=True,
                )
                beam = conventional_multislice_step(
                    beam,
                    transmission,
                    propagator=propagator,
                    antialias_aperture=aperture,
                    order=self._algorithm.order,
                )

        # the atoms outside the incident slab are in no patch
        illumination = np.ones((n_sources, len(block)))
        inside = slab.arrays["block_index"]
        illumination[:, inside] = lit[:, inside]

        return illumination, axes, shape

    def _validate_source(self, source) -> PlaneWave | Probe:
        """A copy of `source` at the beam energy."""
        if not isinstance(source, (PlaneWave, Probe)):
            raise ValueError(
                f"source must be a PlaneWave or a Probe, got {type(source).__name__}"
            )
        source = source.copy()
        if source.energy is None:
            source.energy = self._energy
        elif isinstance(source.energy, BaseDistribution):
            raise ValueError(
                "the incident beam has one energy, but the source has an energy "
                "ensemble; give backscatter_energy for the backscattered electrons"
            )
        elif not np.isclose(float(source.energy), self._energy):
            raise ValueError(
                f"the source's energy ({float(source.energy):g} eV) differs from the "
                f"beam energy ({self._energy:g} eV)"
            )
        return source

    def build(
        self,
        max_batch_directions: int | str = "auto",
        lazy: Optional[bool] = None,
        pbar: bool = False,
    ) -> EBSDPatternImages:
        """Calculate the detector's pixels with every atom lit alike.

        Parameters
        ----------
        max_batch_directions : int or str, optional
            Directions propagated at once; passed to
            :meth:`~abtem.ebsd.reciprocity.EBSD.build`.
        lazy : bool, optional
            If True, return a pattern backed by a dask graph with one task per
            patch. Defaults to the abTEM configuration.
        pbar : bool, optional
            If True, show a progress bar over the patches.

        Returns
        -------
        pattern : EBSDPatternImages
            Of shape ``(columns, rows)`` of ``geometry.shape`` (see
            :class:`~abtem.ebsd.measurements.EBSDPatternImages`), after a
            backscatter-energy axis if several backscattered energies are kept
            apart.
        """
        return self._calculate(None, None, max_batch_directions, lazy, pbar)

    def scan(
        self,
        source: PlaneWave | Probe,
        scan: Optional[BaseScan | Sequence] = None,
        max_batch_directions: int | str = "auto",
        lazy: Optional[bool] = None,
        pbar: bool = False,
    ) -> EBSDPatternImages:
        """Calculate the detector's pixels with the atoms lit by an incident beam.

        The source is propagated along the beam direction through a slab of its
        own, cut about the same `origin`, and lights each atom by its intensity
        there, normalized within each slice; `depth_weight` sets how much each
        depth counts. The slab's ``x`` is the sample's tilt axis, its ``y``,
        and its ``y`` runs down the slope, whatever the orientation: the frame
        of the probe's positions, tilt and aberrations.

        Parameters
        ----------
        source : PlaneWave or Probe
            The incident beam. Its energy, if given, must be the beam energy;
            its grid is matched to the incident slab. Ensemble axes of the
            source, such as a defocus series, are kept.
        scan : BaseScan or array of xy-positions, optional
            Positions of a probe [Å], measured from `origin`. Each gives a
            pattern.
        max_batch_directions : int or str, optional
            Directions propagated at once; passed to
            :meth:`~abtem.ebsd.reciprocity.EBSD.build`.
        lazy : bool, optional
            If True, return a pattern backed by a dask graph with one task per
            patch; the incident beam is calculated first. Defaults to the abTEM
            configuration.
        pbar : bool, optional
            If True, show a progress bar over the patches.

        Returns
        -------
        pattern : EBSDPatternImages
            Of shape ``(columns, rows)`` of ``geometry.shape`` (see
            :class:`~abtem.ebsd.measurements.EBSDPatternImages`), after a
            backscatter-energy axis if several backscattered energies are kept
            apart, then the source's ensemble axes and the scan's.
        """
        source = self._validate_source(source)
        if scan is not None and not isinstance(source, Probe):
            raise ValueError(
                "only a probe source depends on where the probe is, so every "
                "position would give the same pattern; give a Probe as the source"
            )
        return self._calculate(source, scan, max_batch_directions, lazy, pbar)

    def _calculate(
        self,
        source: Optional[PlaneWave | Probe],
        scan: Optional[BaseScan | Sequence],
        max_batch_directions: int | str,
        lazy: Optional[bool],
        pbar: bool,
    ) -> EBSDPatternImages:
        lazy = validate_lazy(lazy)

        rows, columns = self._geometry.shape
        block, origin = self._block_and_origin(lit=source is not None)

        illumination, ensemble_axes, output_shape = None, [], ()
        if source is not None:
            shifted = None
            if scan is not None:
                if not isinstance(scan, BaseScan):
                    scan = CustomScan(scan)
                # measured from origin, which is the incident slab's centre
                centre = np.array(self.incident_cell[:2]) / 2.0
                positions = np.asarray(scan.get_positions()).reshape(-1, 2)
                shifted = CustomScan(positions + centre)

            illumination, ensemble_axes, output_shape = self._illumination(
                source, block, origin, shifted
            )

            if scan is not None:
                # the source's own axes, then the scan's, shaped and labelled as
                # the scan was given rather than as it was run
                ensemble_axes = list(source.ensemble_axes_metadata) + list(
                    scan.ensemble_axes_metadata
                )
                output_shape = tuple(source.ensemble_shape) + tuple(scan.ensemble_shape)

        # every patch averages over the energies itself when that is asked for
        energies, energy_axis = _validate_backscatter_energy(
            self._backscatter_energy, self._energy
        )
        if energy_axis is not None and not _averaged(energy_axis):
            output_shape = (len(energies),) + tuple(output_shape)
            ensemble_axes = [energy_axis] + list(ensemble_axes)

        n_sources = int(np.prod(output_shape)) if output_shape else 1

        array = self._patches(
            block,
            origin,
            illumination,
            n_sources,
            max_batch_directions,
            lazy,
            pbar,
        )
        array = _detector_to_image(array.reshape(output_shape + (rows, columns)))

        metadata = {
            **_energy_metadata(self._energy, energies, energy_axis),
            "label": "backscattered intensity",
            "technique": self._technique,
            "source": "uniform" if source is None else type(source).__name__,
            "euler": [float(a) for a in self._euler],
            "n_patches": self._n_patches,
            "num_configs": (
                1 if self._frozen_phonons is None else self._frozen_phonons.num_configs
            ),
            "max_angle": self.max_angle,
            "sampling": self._sampling,
        }

        return EBSDPatternImages(
            array,
            sampling=self._geometry.pixel_size,
            ensemble_axes_metadata=ensemble_axes,
            metadata=metadata,
        )


class ECPPattern(BaseOrientationPattern):
    """One orientation's electron channelling pattern, calculated directly.

    Takes the same beam directions and Euler angles as
    :meth:`~abtem.ebsd.measurements.SphericalPattern.project` with an
    :class:`~abtem.ebsd.geometry.ECPGeometry`, and returns the same image, but
    calculates each pixel's beam direction directly instead of interpolating a
    reference pattern. Within EMsoft's default cone of 5°, one slab along the
    central beam is accurate; a wider cone can be tiled into patches, as an
    EBSD detector is.

    Parameters
    ----------
    atoms : ase.Atoms or FrozenPhonons
        The crystal's unit cell, or an atomic model of the specimen, in its own
        frame. Give :class:`~abtem.FrozenPhonons` for thermal vibrations.
    geometry : ECPGeometry
        The beam directions, in EMsoft's conventions.
    euler : sequence of three float
        Bunge Euler angles ``(phi1, Phi, phi2)`` of the crystal.
    slab_cell : tuple of three float
        Dimensions of each slab [Å]; the third entry is the thickness along
        the beam. See :class:`~abtem.ebsd.reference.ECPReferencePattern`.
    energy : float
        Energy of the incident beam [eV].
    n_patches : int or None, optional
        Zone axes tiling each hemisphere, as for a reference pattern. If None
        (default), every pixel is calculated in one slab along the central beam.
    degrees, sampling, slice_thickness, repetitions, origin :
        As for :class:`EBSDDetectorPattern`.
    depth_weight, device, algorithm :
        Passed to :class:`~abtem.ebsd.reciprocity.ECP`.
    """

    _technique = "ECP"

    def __init__(
        self,
        atoms: Atoms | FrozenPhonons,
        geometry: ECPGeometry,
        euler: Sequence[float],
        slab_cell: tuple[float, float, float],
        energy: float,
        n_patches: Optional[int] = None,
        degrees: bool = True,
        sampling: Optional[float] = None,
        slice_thickness: float = 1.0,
        repetitions: Optional[tuple[int, int, int]] = None,
        origin: Optional[np.ndarray] = None,
        depth_weight: Optional[DepthWeight] = None,
        device: Optional[str] = None,
        algorithm: FourierMultislice = FourierMultislice(),
    ):
        if not isinstance(geometry, ECPGeometry):
            raise TypeError(
                f"geometry must be an ECPGeometry, got {type(geometry).__name__}"
            )

        super().__init__(
            atoms,
            geometry,
            euler,
            slab_cell,
            energy,
            n_patches=n_patches,
            degrees=degrees,
            sampling=sampling,
            slice_thickness=slice_thickness,
            repetitions=repetitions,
            origin=origin,
            depth_weight=depth_weight,
            device=device,
            algorithm=algorithm,
        )

    def _engine(self, potential, detector: BackscatterDetector, illumination) -> ECP:
        # the detector collects every atom alike, so there is no illumination
        return ECP(
            potential,
            detector,
            self._energy,
            depth_weight=self._depth_weight,
            device=self._device,
            algorithm=self._algorithm,
        )

    def build(
        self,
        max_batch_directions: int | str = "auto",
        lazy: Optional[bool] = None,
        pbar: bool = False,
    ) -> ECPPatternImages:
        """Calculate the pattern's pixels.

        Parameters
        ----------
        max_batch_directions : int or str, optional
            Directions propagated at once; passed to
            :meth:`~abtem.ebsd.reciprocity.ECP.build`.
        lazy : bool, optional
            If True, return a pattern backed by a dask graph with one task per
            patch. Defaults to the abTEM configuration.
        pbar : bool, optional
            If True, show a progress bar over the patches.

        Returns
        -------
        pattern : ECPPatternImages
            Of shape ``(npix, npix)``, pixel ``(i, j)`` as EMsoft's
            ``ECPpattern(i, j)``.
        """
        lazy = validate_lazy(lazy)
        block, origin = self._cut_block(self._slab_cell)
        array = self._patches(block, origin, None, 1, max_batch_directions, lazy, pbar)

        metadata = {
            "energy": self._energy,
            "label": "backscattered intensity",
            "technique": self._technique,
            "euler": [float(a) for a in self._euler],
            "thetac": self._geometry.thetac,
            "n_patches": self._n_patches,
            "num_configs": (
                1 if self._frozen_phonons is None else self._frozen_phonons.num_configs
            ),
            "max_angle": self.max_angle,
            "sampling": self._sampling,
        }

        return ECPPatternImages(
            array.reshape(self._geometry.shape),
            sampling=self._geometry.pixel_size,
            metadata=metadata,
        )
