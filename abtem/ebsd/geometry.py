"""The geometry of an EBSD detector and of an ECP, in EMsoft's conventions.

Each pixel of the flat detector looks along the ray from the illuminated point
through it, a gnomonic projection. The sample and camera tilts rotate these
rays into the sample frame, and the crystal orientation rotates them into the
crystal frame, where a reference pattern is defined.

The parameters are those of EMsoft 5's ``GenerateEBSDDetector``, so a geometry
calibrated for EMsoft 5 can be used unchanged. In kikuchipy, they are the
``"emsoft"`` projection centre, ``sample_tilt`` and ``tilt``, and ``-azimuthal``.
EMsoft 4's ``xpc`` has the opposite sign. Lengths are in micrometres and angles
in degrees. The arithmetic follows kikuchipy's
``_get_direction_cosines_for_fixed_pc``, which works in the sample frame
throughout.

An electron channelling pattern (:class:`ECPGeometry`) has a beam direction in
each pixel instead, laid out as by EMsoft's EMECP.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from abtem.core.utils import CopyMixin, EqualityMixin

__all__ = ["EBSDGeometry", "ECPGeometry", "bunge_rotation"]


def bunge_rotation(
    euler: np.ndarray | Sequence[float], degrees: bool = True
) -> np.ndarray:
    """Orientation matrix from Bunge Euler angles.

    The matrix takes a direction in the sample frame to the crystal frame, as
    in EMsoft, TSL and HKL. It equals ``euler_to_rotation(phi1, Phi, phi2,
    axes="zxz", convention="extrinsic").T`` from :mod:`abtem.atoms`.

    Parameters
    ----------
    euler : np.ndarray
        Bunge angles ``(phi1, Phi, phi2)``, of shape ``(3,)`` or ``(N, 3)``.
    degrees : bool, optional
        If True (default), `euler` is in degrees.

    Returns
    -------
    rotation : np.ndarray
        Matrix of shape ``(3, 3)``, or ``(N, 3, 3)`` for a stack of angles.
    """
    angles = np.asarray(euler, dtype=float)

    squeeze = angles.ndim == 1
    angles = np.atleast_2d(angles)

    if angles.ndim != 2 or angles.shape[-1] != 3:
        raise ValueError(f"euler must have shape (3,) or (N, 3), got {angles.shape}")

    if degrees:
        angles = np.radians(angles)

    phi1, phi, phi2 = angles[:, 0], angles[:, 1], angles[:, 2]
    c1, s1 = np.cos(phi1), np.sin(phi1)
    c, s = np.cos(phi), np.sin(phi)
    c2, s2 = np.cos(phi2), np.sin(phi2)

    rotation = np.empty(angles.shape[:1] + (3, 3))
    rotation[:, 0, 0] = c1 * c2 - s1 * s2 * c
    rotation[:, 0, 1] = s1 * c2 + c1 * s2 * c
    rotation[:, 0, 2] = s2 * s
    rotation[:, 1, 0] = -c1 * s2 - s1 * c2 * c
    rotation[:, 1, 1] = -s1 * s2 + c1 * c2 * c
    rotation[:, 1, 2] = c2 * s
    rotation[:, 2, 0] = s1 * s
    rotation[:, 2, 1] = -c1 * s
    rotation[:, 2, 2] = c

    return rotation[0] if squeeze else rotation


class EBSDGeometry(CopyMixin, EqualityMixin):
    """Where an EBSD detector sits relative to the sample.

    Parameters
    ----------
    shape : two int, optional
        Detector pixels as ``(rows, columns)``, ie. ``(numsy, numsx)`` in
        EMsoft (default ``(120, 120)``).
    detector_distance : float, optional
        Distance from the illuminated point to the scintillator [µm], EMsoft's
        ``L`` (default 15000.0).
    pattern_center : two float, optional
        Pattern centre in pixels, EMsoft 5's ``(xpc, ypc)``, measured from the
        centre of the detector (default ``(0.0, 0.0)``). A positive ``xpc``
        puts it left of the centre in the image, a positive ``ypc`` above.
    pixel_size : float, optional
        Scintillator pixel size [µm], EMsoft's ``delta`` (default 50.0).
    sample_tilt : float, optional
        Tilt of the sample [degrees], EMsoft's ``sig`` (default 70.0).
    camera_tilt : float, optional
        Tilt of the camera below the horizontal [degrees], EMsoft's ``thetac``
        (default 0.0).
    azimuthal_angle : float, optional
        Angle between the sample normal and the detector [degrees], EMsoft's
        ``omega``; kikuchipy's ``azimuthal`` is ``-omega`` (default 0.0).
    """

    def __init__(
        self,
        shape: tuple[int, int] = (120, 120),
        detector_distance: float = 15000.0,
        pattern_center: tuple[float, float] = (0.0, 0.0),
        pixel_size: float = 50.0,
        sample_tilt: float = 70.0,
        camera_tilt: float = 0.0,
        azimuthal_angle: float = 0.0,
    ):
        rows, columns = int(shape[0]), int(shape[1])
        if rows < 1 or columns < 1:
            raise ValueError(f"shape must be positive, got {shape}")

        if detector_distance <= 0.0:
            raise ValueError(
                f"detector_distance must be positive, got {detector_distance}"
            )

        if pixel_size <= 0.0:
            raise ValueError(f"pixel_size must be positive, got {pixel_size}")

        self._shape = (rows, columns)
        self._detector_distance = float(detector_distance)
        self._pattern_center = (float(pattern_center[0]), float(pattern_center[1]))
        self._pixel_size = float(pixel_size)
        self._sample_tilt = float(sample_tilt)
        self._camera_tilt = float(camera_tilt)
        self._azimuthal_angle = float(azimuthal_angle)

    @property
    def shape(self) -> tuple[int, int]:
        """Detector pixels, as ``(rows, columns)``."""
        return self._shape

    @property
    def detector_distance(self) -> float:
        """Distance to the scintillator [µm]."""
        return self._detector_distance

    @property
    def pattern_center(self) -> tuple[float, float]:
        """Pattern centre in pixels from the detector centre."""
        return self._pattern_center

    @property
    def pixel_size(self) -> float:
        """Scintillator pixel size [µm]."""
        return self._pixel_size

    @property
    def sample_tilt(self) -> float:
        """Sample tilt [degrees]."""
        return self._sample_tilt

    @property
    def camera_tilt(self) -> float:
        """Camera tilt [degrees]."""
        return self._camera_tilt

    @property
    def azimuthal_angle(self) -> float:
        """Sample-to-detector azimuth [degrees]."""
        return self._azimuthal_angle

    @property
    def scintillator_coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        """Pixel centres on the scintillator [µm], relative to the pattern centre.

        Returns
        -------
        x, y : np.ndarray
            Of shape ``(columns,)`` and ``(rows,)``. ``x`` runs left to right
            across the columns and ``y`` bottom to top up the rows.
        """
        rows, columns = self._shape
        xpc, ypc = self._pattern_center
        delta = self._pixel_size

        # EMsoft 5's scin_x and scin_y
        x = delta * (np.arange(columns) + 0.5 - columns / 2.0 + xpc)
        y = delta * (rows / 2.0 - 0.5 - np.arange(rows) - ypc)

        return x, y

    @property
    def detector_to_sample(self) -> np.ndarray:
        """Rotation taking a direction in the detector frame to the sample frame.

        Returns
        -------
        rotation : np.ndarray
            Matrix of shape ``(3, 3)``.
        """
        angle = np.radians(self._sample_tilt - self._camera_tilt)
        ca, sa = np.cos(angle), np.sin(angle)
        tilt = np.array([[0.0, -sa, ca], [1.0, 0.0, 0.0], [0.0, ca, sa]])

        omega = np.radians(self._azimuthal_angle)
        cw, sw = np.cos(omega), np.sin(omega)
        azimuth = np.array([[cw, 0.0, sw], [0.0, 1.0, 0.0], [-sw, 0.0, cw]])

        return tilt @ azimuth

    @property
    def directions(self) -> np.ndarray:
        """Unit vector each pixel looks along, in the sample frame.

        Returns
        -------
        directions : np.ndarray
            Of shape ``(rows, columns, 3)``.
        """
        x, y = self.scintillator_coordinates
        rows, columns = self._shape

        rays = np.stack(
            np.broadcast_arrays(
                x[None, :],
                y[:, None],
                np.full((rows, columns), self._detector_distance),
            ),
            axis=-1,
        )

        directions = rays @ self.detector_to_sample.T

        return directions / np.linalg.norm(directions, axis=-1, keepdims=True)

    def rotated_directions(self, euler: np.ndarray, degrees: bool = True) -> np.ndarray:
        """The pixel directions expressed in the crystal frame.

        Parameters
        ----------
        euler : np.ndarray
            Bunge Euler angles of shape ``(3,)`` or ``(N, 3)``.
        degrees : bool, optional
            If True (default), `euler` is in degrees.

        Returns
        -------
        directions : np.ndarray
            Of shape ``(rows, columns, 3)``, or ``(N, rows, columns, 3)``.
        """
        return _rotated(self.directions, euler, degrees)


def _rotated(directions: np.ndarray, euler, degrees: bool) -> np.ndarray:
    """Directions of shape ``(rows, columns, 3)`` in the crystal frame, with a
    leading axis for several orientations."""
    rotation = bunge_rotation(euler, degrees=degrees)

    if rotation.ndim == 2:
        return directions @ rotation.T

    return np.einsum("nij,rcj->nrci", rotation, directions)


class ECPGeometry(CopyMixin, EqualityMixin):
    """The incident beam directions of an electron channelling pattern.

    As in EMsoft's EMECP, the beam is rocked over a cone of half-angle `thetac`
    about the sample normal ``z``, and each of the ``npix`` by ``npix`` pixels
    holds one beam direction. Pixel ``(i, j)`` has the beam arriving from
    ``(-t + i d, -t + j d, 1)``, normalized, with ``t = tan(thetac)`` and
    ``d = 2 t / (npix - 1)``: the pixels are even in ``tan``, as for a beam
    scanned over a flat field. The beam travels along the negative of this
    direction, into the sample, as the beam of
    :class:`~abtem.ebsd.detector_pattern.EBSDDetectorPattern` does. The crystal
    orientation rotates these directions into the crystal frame, where a
    reference pattern is defined.

    EMsoft's sample tilt and annular detector set only its background, the
    fraction of backscattered electrons that reach the detector, which abTEM
    does not calculate; they are not parameters here.

    Parameters
    ----------
    thetac : float, optional
        Half-angle of the cone of beam directions [degrees], EMsoft's
        ``thetac`` (default 5.0).
    npix : int, optional
        Pixels along each side of the pattern, EMsoft's ``npix`` (default 256).
    """

    def __init__(self, thetac: float = 5.0, npix: int = 256):
        if not 0.0 < thetac < 90.0:
            raise ValueError(f"thetac must be between 0 and 90 degrees, got {thetac}")

        if int(npix) < 2:
            raise ValueError(f"npix must be at least 2, got {npix}")

        self._thetac = float(thetac)
        self._npix = int(npix)

    @property
    def thetac(self) -> float:
        """Half-angle of the cone of beam directions [degrees]."""
        return self._thetac

    @property
    def npix(self) -> int:
        """Pixels along each side of the pattern."""
        return self._npix

    @property
    def shape(self) -> tuple[int, int]:
        """Pixels of the pattern, ``(npix, npix)``."""
        return (self._npix, self._npix)

    @property
    def pixel_size(self) -> float:
        """Step in ``tan`` of the beam angle between pixels, ``d``."""
        return 2.0 * np.tan(np.radians(self._thetac)) / (self._npix - 1)

    @property
    def directions(self) -> np.ndarray:
        """The direction each pixel's beam arrives from, of shape
        ``(npix, npix, 3)``."""
        steps = (np.arange(self._npix) - (self._npix - 1) / 2.0) * self.pixel_size
        x, y = np.meshgrid(steps, steps, indexing="ij")
        directions = np.stack([x, y, np.ones_like(x)], axis=-1)
        return directions / np.linalg.norm(directions, axis=-1, keepdims=True)

    def rotated_directions(self, euler: np.ndarray, degrees: bool = True) -> np.ndarray:
        """The directions the beams arrive from, in the crystal frame.

        Parameters
        ----------
        euler : np.ndarray
            Bunge Euler angles of shape ``(3,)`` or ``(N, 3)``, in EMsoft's TSL
            convention; add 90° to ``phi1`` of EMsoft's ``'hkl'`` angles.
        degrees : bool, optional
            If True (default), `euler` is in degrees.

        Returns
        -------
        directions : np.ndarray
            Of shape ``(npix, npix, 3)``, or ``(N, npix, npix, 3)``.
        """
        return _rotated(self.directions, euler, degrees)
