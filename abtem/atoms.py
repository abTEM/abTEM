"""Module for modifying ASE `Atoms` objects for use in abTEM."""

from __future__ import annotations

import contextlib
import contextvars
import itertools
import os
import sys
import warnings
from numbers import Number
from typing import Any, Dict, Sequence, SupportsFloat, TypeGuard, Union

import numpy as np
from ase import Atoms, data
from ase.build.tools import cut, rotation_matrix
from ase.cell import Cell
from ase.data import chemical_symbols
from scipy.cluster.hierarchy import fcluster, linkage  # type: ignore
from scipy.spatial.distance import pdist  # type: ignore

from abtem.adp import (
    _cartesian_adp,
    _record_adp_frame,
    _resolve_adp_frame,
    _store_adp,
    _transform_adp_array,
    adp_kinds,
)
from abtem.core.utils import get_dtype, is_scalar, label_to_index

axis_mapping = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def euler_sequence(axes: str, convention: str) -> tuple[int, int, int, int]:
    """
    Parameters
    ----------
    axes : str
        Specifies the order of rotation axes. It should be a string representing a valid
        combination of the letters 'x', 'y', and 'z' in any order. For example, 'xyz'
        represents a sequence of rotations about the x-axis, y-axis, and z-axis in that
        order.
    convention : str
        Specifies the convention used for the Euler angles. It should be either
        'intrinsic' or 'static' for rotations applied to a fixed frame or 'extrinsic' or
        'rotating' for rotations applied to a rotating frame.

    Returns
    -------
    tuple
        A tuple of four angles (theta1, theta2, theta3, phi) representing the Euler
        sequence specified by the given axes and convention.

    Raises
    ------
    ValueError
        If the given convention is not one of the valid options ('intrinsic', 'static',
        'extrinsic', 'rotating').

    """
    if convention in ("intrinsic", "static"):
        sequences = {
            "xyz": (0, 0, 0, 0),
            "xyx": (0, 0, 1, 0),
            "xzy": (0, 1, 0, 0),
            "xzx": (0, 1, 1, 0),
            "yzx": (1, 0, 0, 0),
            "yzy": (1, 0, 1, 0),
            "yxz": (1, 1, 0, 0),
            "yxy": (1, 1, 1, 0),
            "zxy": (2, 0, 0, 0),
            "zxz": (2, 0, 1, 0),
            "zyx": (2, 1, 0, 0),
            "zyz": (2, 1, 1, 0),
        }
    elif convention in ("extrinsic", "rotating"):
        sequences = {
            "zyx": (0, 0, 0, 1),
            "xyx": (0, 0, 1, 1),
            "yzx": (0, 1, 0, 1),
            "xzx": (0, 1, 1, 1),
            "xzy": (1, 0, 0, 1),
            "yzy": (1, 0, 1, 1),
            "zxy": (1, 1, 0, 1),
            "yxy": (1, 1, 1, 1),
            "yxz": (2, 0, 0, 1),
            "zxz": (2, 0, 1, 1),
            "xyz": (2, 1, 0, 1),
            "zyz": (2, 1, 1, 1),
        }
    else:
        raise ValueError(
            f"convention must be either 'intrinsic', 'static', 'extrinsic', or"
            f"rotating', not {convention}."
        )

    return sequences[axes]


def plane_to_axes(plane: str) -> tuple[int, ...]:
    """
    Convert string representation of Cartesian axes to numerical.

    Parameters
    ----------
    plane : str
        String representation of axes.

    Returns
    -------
    axes : tuple
        Numerical representation of axes.
    """
    axis_map = {"x": 0, "y": 1, "z": 2}
    axes = tuple(axis_map[axis] for axis in plane)
    last_axis = {0, 1, 2} - set(axes)
    return axes + (last_axis.pop(),)


#: The axis of the potential (0 for `x`, 1 for `y`, 2 for `z`) that is reversed
#: when a plane given as a string is an odd permutation of the axes ("xz", "yx" and
#: "zy"). A permutation of the axes alone would be a reflection; reversing one axis
#: makes it a rotation. The second image axis `y` is reversed, so the beam keeps
#: the direction and the entry face it had when the axes were only permuted (for
#: "xz" it runs along +`y` of the atoms and enters at their y = 0 face); only the
#: projected image is reversed along its second axis. Every site that rotates
#: atoms, grids or vector components to a plane takes the reversed axis from
#: `_plane_rotation`. Reversing `x` instead (0) would also need `_standardize_cell`
#: changed: for a cell rotated about the beam it rotates the first in-plane
#: lattice vector onto +`x`, which turns a reversed `x` into a reversed `y`.
_ODD_PLANE_REVERSED_AXIS = 1


def _plane_rotation(plane: str) -> np.ndarray:
    """
    The proper rotation `rotate_atoms_to_plane` applies to the atoms for a plane
    given as a string, as a 3x3 matrix acting on row vectors (its columns are the
    new axes in the frame of the atoms).

    The first axis named by `plane` becomes `x`, the second `y`, and the remaining
    axis `z`. For "xy", "yz" and "zx" that is a rotation. For "xz", "yx" and "zy"
    it is a reflection, so the axis `_ODD_PLANE_REVERSED_AXIS` is also reversed.
    """
    axes = plane_to_axes(plane)
    rotation = np.eye(3)[:, list(axes)]
    if np.linalg.det(rotation) < 0.0:
        rotation[:, _ODD_PLANE_REVERSED_AXIS] *= -1.0
    return rotation


def _plane_reversed_axes(plane: str) -> list[int]:
    """The axes of the frame of `plane` that point against the axis of the atoms
    they come from."""
    return [int(i) for i in np.flatnonzero(_plane_rotation(plane).sum(axis=0) < 0.0)]


def _grid_to_plane(array, plane: str, first_axis: int = 0):
    """
    The values of a periodic grid over an orthogonal cell, as on the grid over the
    cell rotated to `plane` by `rotate_atoms_to_plane`.

    The three spatial axes of `array` start at `first_axis`. Grid point k sits at k
    times the spacing, so along a reversed axis the point k goes to -k modulo the
    number of points, as a position does when it is wrapped back into the cell.
    """
    axes = plane_to_axes(plane)
    spatial = [first_axis + i for i in range(3)]
    array = np.moveaxis(array, [first_axis + axis for axis in axes], spatial)
    for axis in _plane_reversed_axes(plane):
        array = np.roll(np.flip(array, axis=spatial[axis]), 1, axis=spatial[axis])
    return array


def _vector_field_to_plane(array, plane: str):
    """
    A vector field of shape (3, nx, ny, nz) on a periodic grid over an orthogonal
    cell, as on the grid over the cell rotated to `plane`: the grid is moved as by
    `_grid_to_plane` and the components are rotated with the positions.

    The rotation is proper, so a pseudovector, such as a magnetic field, rotates the
    same way as a vector.
    """
    array = _grid_to_plane(array, plane, first_axis=1)
    array = array[list(plane_to_axes(plane))]
    for axis in _plane_reversed_axes(plane):
        array[axis] = -array[axis]
    return array


# The per-atom arrays that hold a pseudovector for each atom, which turn with the
# atoms when they are rotated.
_PSEUDOVECTOR_ARRAYS = ("magnetic_moments",)


def _rotate_pseudovector_arrays(atoms: Atoms, linear_map: np.ndarray) -> None:
    """
    Turn the per-atom pseudovectors of `atoms`, such as magnetic moments, in place
    with the linear map applied to their positions (a 3x3 matrix acting on row
    vectors).

    A pseudovector turns with the rotation part of the map, the orthogonal factor
    of its polar decomposition: a strain has no single rule for it and leaves it.
    Under an improper rotation it also changes sign.
    """
    names = [name for name in _PSEUDOVECTOR_ARRAYS if atoms.has(name)]
    if not names:
        return

    u, _, vt = np.linalg.svd(np.asarray(linear_map, dtype=float))
    rotation = u @ vt
    rotation = rotation * np.sign(np.linalg.det(rotation))
    for name in names:
        vectors = atoms.get_array(name)
        atoms.set_array(name, (vectors @ rotation).astype(vectors.dtype))


def _transform_per_atom_arrays(atoms: Atoms, linear_map: np.ndarray) -> None:
    """
    Transform the per-atom arrays of `atoms` that depend on the frame in place with
    the linear map applied to their positions (a 3x3 matrix acting on row vectors):
    the pseudovectors, such as magnetic moments (see `_rotate_pseudovector_arrays`),
    and the ADP tensors (see `abtem.adp.transform_adp`).
    """
    _rotate_pseudovector_arrays(atoms, linear_map)
    _transform_adp_array(atoms, linear_map)


def is_cell_hexagonal(atoms: Atoms | Cell) -> bool:
    """
    Check whether the cell of given atoms is hexagonal.

    Parameters
    ----------
    atoms : ase.Atoms
        The atoms that should be checked.

    Returns
    -------
    hexagonal : bool
        True if cell is hexagonal.
    """
    if isinstance(atoms, Atoms):
        cell = np.array(atoms.get_cell())
    else:
        cell = np.array(atoms)

    a = np.linalg.norm(cell[0], axis=0)
    b = np.linalg.norm(cell[1], axis=0)
    c = np.linalg.norm(cell[2], axis=0)
    angle = np.arccos(np.dot(cell[0], cell[1]) / (a * b))

    return (
        np.isclose(a, b)
        & (np.isclose(angle, np.pi / 3) | np.isclose(angle, 2 * np.pi / 3))
        & (c == cell[2, 2])
    )


def is_cell_orthogonal(cell: Atoms | Cell | np.ndarray, tol: float = 1e-12):
    """
    Check whether atoms have an orthogonal cell.

    Parameters
    ----------
    cell : ase.Atoms
        The atoms that should be checked.
    tol : float
        Components of the lattice vectors below this value are considered to be zero.

    Returns
    -------
    orthogonal : bool
        True if cell is orthogonal.
    """
    if hasattr(cell, "cell"):
        cell = cell.cell

    cell = np.array(cell)

    assert isinstance(cell, np.ndarray)

    return not np.any(np.abs(cell[~np.eye(3, dtype=bool)]) > tol)


def is_cell_valid(atoms: Atoms, tol: float = 1e-12) -> bool:
    """
    Check whether the cell of given atoms can be converted to a structure usable by
    abTEM.

    Parameters
    ----------
    atoms : ase.Atoms
        The atoms that should be checked.
    tol : float
        Components of the lattice vectors whose magnitude is below this value are
        considered to be zero.

    Returns
    -------
    valid : bool
        True if the atomic structure is usable by abTEM.
    """
    cell = np.array(atoms.cell)

    if np.abs(cell[0, 0] - np.linalg.norm(cell[0])) > tol:
        return False

    if np.abs(cell[1, 2]) > tol:
        return False

    if np.abs(cell[2, 2] - np.linalg.norm(cell[2])) > tol:
        return False

    return True


def standardize_cell(atoms: Atoms, tol: float = 1e-12) -> Atoms:
    """
    Standardize the cell of given atoms. The atoms are rotated so that one of the
    lattice vectors in the `xy`-plane is aligned with the `x`-axis, and then all the
    lattice vectors are made positive.

    Parameters
    ----------
    atoms : ase.Atoms
        The atoms that should be standardized.
    tol : float
        Components of the lattice vectors whose magnitude is below this value are
        considered to be zero.

    Returns
    -------
    atoms : ase.Atoms
        The standardized atoms.
    """
    return _standardize_cell(atoms, tol)[0]


def _standardize_cell(atoms: Atoms, tol: float = 1e-12) -> tuple[Atoms, np.ndarray]:
    """`standardize_cell`, also returning the rotation it applies to the
    positions, as a 3x3 matrix acting on row vectors."""
    # apply a rotation of the cell made outside abTEM to the ADP tensors first
    atoms = _resolve_adp_frame(atoms).copy()

    cell = np.array(atoms.cell)

    vertical_vector = np.where(np.all(np.abs(cell[:, :2]) < tol, axis=1))[0]

    if len(vertical_vector) != 1:
        raise RuntimeError("Invalid cell: no vertical lattice vector.")

    if np.all(np.sum(np.abs(atoms.cell) < 1e-6, axis=0) == 2):
        new_order = np.argmax(np.abs(cell), axis=0)
        atoms.set_cell(np.diag(np.abs(cell[new_order])))
        # the lattice vectors are relabelled, the atoms are not moved
        _record_adp_frame(atoms)

        atoms.pbc = True
        atoms.wrap()
        return atoms, np.eye(3)

    xy = np.delete(cell, vertical_vector[0], axis=0)

    xy_norm = np.abs(xy / np.linalg.norm(xy, axis=1, keepdims=True))
    xy = xy[np.argsort(xy_norm[:, 0], axis=0)[::-1]]

    cell[[vertical_vector[0], 2]] = cell[[2, vertical_vector[0]]]
    cell[:2] = xy

    r = np.arctan2(cell[0, 1], cell[0, 0]) / np.pi * 180
    atoms.set_cell(cell)

    rotation = np.eye(3)
    if r != 0.0:
        atoms.rotate(-r, "z", rotate_cell=True)
        # The images of the unit vectors under the same rotation.
        unit_vectors = Atoms(positions=np.eye(3))
        unit_vectors.rotate(-r, "z")
        rotation = unit_vectors.positions
        _transform_per_atom_arrays(atoms, rotation)

    if not np.all(atoms.cell.lengths() == np.abs(np.diag(atoms.cell))):
        raise RuntimeError("Cell has non-orthogonal lattice vectors.")

    atoms.set_cell(np.diag(np.abs(atoms.get_cell())))
    _record_adp_frame(atoms)

    atoms.pbc = True
    atoms.wrap()

    if not is_cell_valid(atoms, tol):
        raise RuntimeError(
            "This cell cannot be made orthogonal using currently implemented methods."
        )

    return atoms, rotation


def rotation_matrix_to_euler(
    R: np.ndarray, axes: str = "xyz", convention: str = "intrinsic", eps: float = 1e-6
) -> tuple[float, float, float]:
    """
    Convert a Cartesian rotation matrix to Euler angles.

    Parameters
    ----------
    R : numpy.ndarray
        Rotation array of dimension 3x3.
    axes : str
        String representation of Cartesian axes.
    convention : str, optional
        Convention for rotation order. Default is "intrinsic".
    eps : float
        Components of the rotation matrix whose magnitude is below this value are
        ignored.

    Returns
    -------
    angles : tuple
        Euler angles corresponding to the given rotation matrix.
    """

    first_axis, parity, repetition, frame = euler_sequence(axes, convention)
    next_axis = [1, 2, 0, 1]

    i = first_axis
    j = next_axis[i + parity]
    k = next_axis[i - parity + 1]

    R = np.array(R, dtype=float)
    if repetition:
        sy = np.sqrt(R[i, j] * R[i, j] + R[i, k] * R[i, k])
        if sy > eps:
            ax = np.arctan2(R[i, j], R[i, k])
            ay = np.arctan2(sy, R[i, i])
            az = np.arctan2(R[j, i], -R[k, i])
        else:
            ax = np.arctan2(-R[j, k], R[j, j])
            ay = np.arctan2(sy, R[i, i])
            az = 0.0
    else:
        cy = np.sqrt(R[i, i] * R[i, i] + R[j, i] * R[j, i])
        if cy > eps:
            ax = np.arctan2(R[k, j], R[k, k])
            ay = np.arctan2(-R[k, i], cy)
            az = np.arctan2(R[j, i], R[i, i])
        else:
            ax = np.arctan2(-R[j, k], R[j, j])
            ay = np.arctan2(-R[k, i], cy)
            az = 0.0

    if parity:
        ax, ay, az = -ax, -ay, -az
    if frame:
        ax, az = az, ax
    return ax, ay, az


def euler_to_rotation(
    ai: float, aj: float, ak: float, axes: str = "xyz", convention: str = "intrinsic"
) -> np.ndarray:
    """
    Convert sequence of Euler angles to Cartesian rotation matrix.

    Parameters
    ----------
    ai : float
        First Euler angle [rad].
    aj : float
        Second Euler angle [rad].
    ak : float
        Third Euler angle [rad].
    axes : str, optional
        String representation of the axes of rotation. Default is "xyz".
    convention : str, optional
        Convention for rotation order. Default is "intrinsic".

    Returns
    -------
    R : ndarray
        3x3 rotation matrix

    """
    firstaxis, parity, repetition, frame = euler_sequence(axes, convention)

    next_axis = [1, 2, 0, 1]

    i = firstaxis
    j = next_axis[i + parity]
    k = next_axis[i - parity + 1]

    if frame:
        ai, ak = ak, ai
    if parity:
        ai, aj, ak = -ai, -aj, -ak

    si, sj, sk = np.sin(ai), np.sin(aj), np.sin(ak)
    ci, cj, ck = np.cos(ai), np.cos(aj), np.cos(ak)
    cc, cs = ci * ck, ci * sk
    sc, ss = si * ck, si * sk

    R = np.eye(3)
    if repetition:
        R[i, i] = cj
        R[i, j] = sj * si
        R[i, k] = sj * ci
        R[j, i] = sj * sk
        R[j, j] = -cj * ss + cc
        R[j, k] = -cj * cs - sc
        R[k, i] = -sj * ck
        R[k, j] = cj * sc + cs
        R[k, k] = cj * cc - ss
    else:
        R[i, i] = cj * ck
        R[i, j] = sj * sc - cs
        R[i, k] = sj * cc + ss
        R[j, i] = cj * sk
        R[j, j] = sj * ss + cc
        R[j, k] = sj * cs - sc
        R[k, i] = -sj
        R[k, j] = cj * si
        R[k, k] = cj * ci
    return R


def decompose_affine_transform(
    affine_transform: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Decompose an affine transform into rotation, scale and shear.

    Parameters
    ----------
    affine_transform : numpy.ndarray
        Matrix representation of an affine transformation of dimension 3x3.

    Returns
    -------
    decomposition : {(3,), (3,), (3,)} tuple
        Decomposition of the affine transformation into a tuple of length 3 whose items
        are arrays of dimension 3 representing rotation, scale and shear.
    """
    ZS = np.linalg.cholesky(np.dot(affine_transform.T, affine_transform)).T

    scale = np.diag(ZS)

    shear = ZS / scale[:, None]
    shear = shear[np.triu_indices(3, 1)]

    rotation = np.dot(affine_transform, np.linalg.inv(ZS))

    if np.linalg.det(rotation) < 0:
        scale[0] *= -1
        ZS[0] *= -1
        rotation = np.dot(affine_transform, np.linalg.inv(ZS))

    return rotation, scale, shear


def pretty_print_transform(decomposed: tuple[np.ndarray, np.ndarray, np.ndarray]):
    """
    Print a decomposed transformation in an easy-to-read manner.

    Parameters
    ----------
    decomposed : tuple of numpy.ndarray
        Tuple of length 3 whose items are arrays of dimension 3 representing rotation,
        scale and shear.
    """
    euler_angles = decomposed[0] / np.pi * 180
    strains = (decomposed[1] - 1) * 100
    shear = (decomposed[2]) * 100
    print(
        (
            f"Euler angles (degrees): \t x = {euler_angles[0]:.3f}, "
            f"\t y = {euler_angles[1]:.3f}, \t z = {euler_angles[2]:.3f}"
        )
    )
    print(
        f"Normal strains (percent): \t x = {strains[0]:.3f}, \t y = {strains[1]:.3f}, "
        f"\t z = {strains[2]:.3f}"
    )
    print(
        f"Shear strains (percent): \t xy = {shear[0]:.3f}, \t xz = {shear[1]:.3f},"
        f"\t xz = {shear[2]:.3f}"
    )


def merge_close_atoms(atoms: Atoms, tol: float = 1e-7) -> Atoms:
    """
    Merge atoms that are closer in distance to each other than the given tolerance.

    Parameters
    ----------
    atoms : ase.Atoms
        Atoms to merge.
    tol : float
        Atoms closer to each other than this value are merged if they have identical
        atomic numbers and ADP tensors (see `abtem.adp`).

    Returns
    -------
    merged_atoms : ase.Atoms
        Merged atoms.
    """
    if len(atoms) < 2:
        return atoms

    atoms = wrap_with_tolerance(atoms)

    new_points = np.zeros_like(atoms.positions)
    # the first of the merged atoms, which the others share their kind with
    sources = np.zeros(len(atoms), dtype=int)

    adp = _cartesian_adp(atoms)
    kinds, kind_of_atom = adp_kinds(atoms.numbers, adp)

    k = 0
    for kind in np.argsort(kinds[:, 0], kind="stable"):
        members = np.where(kind_of_atom == kind)[0]
        points = atoms.positions[members]
        if len(points) == 1:
            clusters = np.ones(1, dtype=int)
        else:
            clusters = fcluster(
                linkage(pdist(points), method="complete"), tol, criterion="distance"
            )

        i = 0
        for cluster in label_to_index(clusters):
            if len(cluster) > 0:
                new_points[k + i] = np.mean(points[cluster], axis=0)
                sources[k + i] = members[cluster[0]]
                i += 1

        k += i

    new_atoms = Atoms(
        positions=new_points[:k], numbers=atoms.numbers[sources[:k]], cell=atoms.cell
    )
    if adp is not None:
        _store_adp(new_atoms, adp[sources[:k]])
        _record_adp_frame(new_atoms)

    return new_atoms


def wrap_with_tolerance(atoms: Atoms, tol: float = 1e-6) -> Atoms:
    """
    Wrap atoms that are closer to cell boundaries than the given tolerance.

    Parameters
    ----------
    atoms : ase.Atoms
        Atoms to be wrapped.
    tol : float
        Minimum distance to any cell boundary.

    Returns
    -------
    atoms : ase.Atoms
        Wrapped atoms.
    """
    atoms = atoms.copy()

    atoms.wrap()
    d = np.linalg.norm(np.array(atoms.cell), axis=0)
    tol = tol / d
    scaled_positions = atoms.get_scaled_positions()
    scaled_positions = ((tol + scaled_positions) % 1) - tol

    atoms.positions[:] = atoms.cell.cartesian_positions(scaled_positions)
    return atoms


def shrink_cell(
    atoms: Atoms, repetitions: tuple[int, int] = (2, 3), tol: float = 1e-6
) -> Atoms:
    """
    Find and return the smallest non-repeating cell for the given atoms.

    Parameters
    ----------
    atoms : ase.Atoms
        Atoms whose repetition is to be removed.
    repetitions : tuple
        Integer number of repetitions in `x` and `y` directions to be checked.
    tol : float
        Repetitions with a mismatch smaller than this value are considered to be
        repeated.

    Returns
    -------
    atoms : ase.Atoms
        Smallest non-repeating cell for the given atoms.
    """

    if len(atoms) == 0:
        raise ValueError("shrink_cell needs at least one atom")

    atoms = wrap_with_tolerance(atoms, tol=tol)

    for repetition in repetitions:
        for i in range(3):
            while True:
                atoms_copy = atoms.copy()
                atoms_copy.cell[i] = atoms_copy.cell[i] / repetition

                atoms_copy = wrap_with_tolerance(atoms_copy)

                old_len = len(atoms_copy)
                atoms_copy = merge_close_atoms(atoms_copy, tol=1e-5)

                if len(atoms_copy) != old_len // repetition:
                    break

                atoms = atoms_copy

    return atoms


def rotation_matrix_from_plane(
    plane: str | tuple[tuple[float, float, float], tuple[float, float, float]] = "xy",
) -> np.ndarray:
    """
    Give the rotation matrix corresponding to a rotation from a given plane to the `xy`
    plane.

    Parameters
    ----------
    plane : str or tuple of tuple
        Plane from which to rotate given either as a string or two tuples.

    Returns
    -------
    rotation : numpy.ndarray
        Rotation matrix of dimension 3x3.
    """
    if isinstance(plane, str):
        assert len(plane) == 2
        x_vector = np.array(axis_mapping[plane[0]])
        y_vector = np.array(axis_mapping[plane[1]])
    elif isinstance(plane, tuple):
        assert len(plane) == 2
        x_vector = np.array(plane[0])
        y_vector = np.array(plane[1])
    else:
        raise ValueError()

    old_x_vector = np.array([1.0, 0.0, 0.0])
    old_y_vector = np.array([0.0, 1.0, 0.0])

    if np.any(x_vector != old_x_vector) or np.any(y_vector != old_y_vector):
        return rotation_matrix(old_x_vector, x_vector, old_y_vector, y_vector)
    else:
        return np.eye(3)


def rotate_atoms(
    atoms: Atoms,
    axes: str = "zxz",
    angles: float | tuple[float, float, float] = (0.0, 0.0, 0.0),
    convention: str = "intrinsic",
) -> Atoms:
    """
    Rotate the positions and cell vectors of atoms using Euler angles.

    Parameters
    ----------
    atoms : Atoms
        The atoms object to rotate.
    axes : str, optional
        The sequence of axes for rotation. Default is "zxz".
    angles : tuple[float, float, float], optional
        The Euler angles in radians. Default is (0.0, 0.0, 0.0).
    convention : str, optional
        The convention for Euler angles. Default is "intrinsic".

    Returns
    -------
    Atoms
        The rotated atoms object.
    """
    # apply a rotation of the cell made outside abTEM to the ADP tensors first
    atoms = _resolve_adp_frame(atoms).copy()

    if is_scalar(angles):
        padded_angles = (float(angles), 0.0, 0.0)
    else:
        assert isinstance(angles, tuple)
        assert len(angles) == 3
        padded_angles = (float(angles[0]), float(angles[1]), float(angles[2]))
        # padded_angles = tuple(
        #     float(angles[i]) if i < len(angles) else 0.0 for i in range(3)
        # )

    assert isinstance(padded_angles, tuple) and len(padded_angles) == 3

    if not len(padded_angles) == 3:
        raise ValueError("Angles must be a tuple of length 3.")

    axes = axes + "x" * (3 - len(axes))

    R = euler_to_rotation(*padded_angles, axes=axes, convention=convention)

    atoms.positions[:] = np.dot(atoms.positions, R.T)
    atoms.cell[:] = np.dot(atoms.cell, R.T)
    _transform_per_atom_arrays(atoms, R.T)
    return atoms


def rotate_atoms_to_plane(
    atoms: Atoms,
    plane: str | tuple[tuple[float, float, float], tuple[float, float, float]] = "xy",
) -> Atoms:
    """
    Rotate atoms so that a given plane becomes their `xy` plane.

    The first axis named by `plane` becomes `x`, the second `y` and the remaining
    axis `z`, the propagation direction. The result is a rotation, never a mirror
    image: for "xz", "yx" and "zy", where those axes alone would be a reflection,
    the new `y` is the second named axis reversed. For "xz" the new `x` is `x`,
    the new `y` is -`z` and the new `z` is `y` of the given atoms, so the beam
    runs along +`y` and the image is reversed along its second axis. The atoms are
    wrapped into the rotated cell.

    Parameters
    ----------
    atoms : ASE `Atoms` objet
        Atoms to be rotated.
    plane : str or tuple of tuple
        Plane to be rotated into given as either a string or two tuples.

    Returns
    -------
    rotated : ase.Atoms
        Rotated atoms.
    """
    if plane == "xy":
        return atoms

    return _rotate_atoms_to_plane(atoms, plane)[0]


def _rotate_atoms_to_plane(
    atoms: Atoms,
    plane: str | tuple[tuple[float, float, float], tuple[float, float, float]] = "xy",
) -> tuple[Atoms, np.ndarray]:
    """`rotate_atoms_to_plane`, also returning the linear map it applies to the
    positions, as a 3x3 matrix acting on row vectors."""
    if plane == "xy":
        return atoms, np.eye(3)

    if not isinstance(plane, str):
        raise NotImplementedError("plane must be given as a string, such as 'xz'.")

    # apply a rotation of the cell made outside abTEM to the ADP tensors first
    atoms = _resolve_adp_frame(atoms).copy()
    rotation = _plane_rotation(plane)

    # A reversed axis gives the cell a negative lattice vector and the atoms
    # negative coordinates along it; `_standardize_cell` makes the vector positive
    # and wraps the atoms back into the cell, which translates them by it.
    atoms.positions[:] = atoms.positions @ rotation
    atoms.cell[:] = np.array(atoms.cell) @ rotation
    _transform_per_atom_arrays(atoms, rotation)

    atoms, standard_rotation = _standardize_cell(atoms)

    return atoms, rotation @ standard_rotation


def flip_atoms(atoms: Atoms, axis: int = 2) -> Atoms:
    """
    Inverts the positions of atoms along a given axis.

    Parameters
    ----------
    atoms : ase.Atoms
        Atoms to be inverted.
    axis : int
        Integer representing the Cartesian axis (0 is `x`, 1 is `y`, and the default 2
        is `z`).

    Returns
    -------
    atoms : ase.Atoms
        Inverted atoms.
    """
    # apply a rotation of the cell made outside abTEM to the ADP tensors first
    atoms = _resolve_adp_frame(atoms).copy()
    atoms.positions[:, axis] = atoms.cell[axis, axis] - atoms.positions[:, axis]
    mirror = np.eye(3)
    mirror[axis, axis] = -1.0
    _transform_per_atom_arrays(atoms, mirror)
    return atoms


def best_orthogonal_cell(
    cell: np.ndarray,
    max_repetitions: int | tuple[int, int, int] = 5,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Find the closest orthogonal cell for a given cell given a maximum number of
    repetitions in all directions.

    Parameters
    ----------
    cell : numpy.ndarray
        Cell of dimensions 3x3.
    max_repetitions : int
        Maximum number of allowed repetitions (default is 5).
    eps : float
        Lattice vector components below this value are considered to be zero.

    Returns
    -------
    cell : numpy.ndarray
        Closest orthogonal cell found.
    """
    zero_vectors = np.linalg.norm(cell, axis=0) < eps

    if zero_vectors.sum() > 1:
        raise RuntimeError(
            "Two or more lattice vectors of the provided `Atoms` object have no length."
        )

    if isinstance(max_repetitions, int):
        max_repetitions = (max_repetitions,) * 3

    assert isinstance(max_repetitions, tuple)

    nx = np.arange(-max_repetitions[0], max_repetitions[0] + 1)
    ny = np.arange(-max_repetitions[1], max_repetitions[1] + 1)
    nz = np.arange(-max_repetitions[2], max_repetitions[2] + 1)

    a, b, c = cell
    vectors = np.abs(
        (
            (nx[:, None] * a[None])[:, None, None]
            + (ny[:, None] * b[None])[None, :, None]
            + (nz[:, None] * c[None])[None, None, :]
        )
    )

    norm = np.linalg.norm(vectors, axis=-1)
    nonzero = norm > eps
    norm[nonzero == 0] = eps

    new_vectors = []
    for i in range(3):
        angles = vectors[..., i] / norm

        small_angles = np.abs(angles.max() - angles < eps)

        small_angles = np.where(small_angles * nonzero)

        shortest_small_angles = np.argmin(np.linalg.norm(vectors[small_angles], axis=1))

        new_vector = np.array(
            [
                nx[small_angles[0][shortest_small_angles]],
                ny[small_angles[1][shortest_small_angles]],
                nz[small_angles[2][shortest_small_angles]],
            ]
        )

        new_vector = np.sign(np.dot(new_vector, cell)[i]) * new_vector
        new_vectors.append(new_vector)

    cell = np.dot(new_vectors, np.array(cell))
    return np.linalg.norm(cell, axis=0)


def _snap_scaled_positions_to_cell_boundary(atoms: Atoms, tolerance: float) -> None:
    """
    Snap scaled positions that are within `tolerance` (in Angstrom, along the
    relevant lattice vector) of a cell boundary to exactly 0.

    Relaxed structures from DFT or machine-learned potentials often leave atoms
    that are physically on a cell boundary or corner with a tiny numerical
    residual, e.g. a scaled coordinate of -1e-9 instead of exactly 0. Since
    `ase.build.tools.cut` (used to build the orthogonal supercell) computes
    scaled positions with a plain `% 1.0`, such a residual wraps to just below
    1.0 rather than staying just above 0.0 depending on its sign, and is then
    silently excluded by `cut`'s boundary mask. This makes `orthogonalize_cell`
    non-deterministic under sub-tolerance numerical noise, dropping atoms for
    some inputs but not others even though they represent the same structure.
    """
    scaled = atoms.get_scaled_positions(wrap=False)
    lengths = atoms.cell.lengths()
    lengths[lengths == 0] = 1.0
    eps = tolerance / lengths
    near_boundary = np.abs(scaled - np.round(scaled)) < eps
    scaled[near_boundary] = np.round(scaled[near_boundary])
    atoms.set_scaled_positions(scaled % 1.0)


class _NoWholeRepetitionError(ValueError):
    """The box holds no whole repetition of the cell along some direction."""


def _box_repetitions(cell, box) -> np.ndarray:
    """
    The lattice vectors of the repetition of `cell` that fills `box`, as an integer
    matrix in units of the lattice vectors of `cell`.

    Raises
    ------
    _NoWholeRepetitionError
        A ValueError, if the box holds no whole repetition of the cell along some
        direction, i.e. the integer matrix is singular. A direction shorter than
        about half a period rounds to no repetition.
    """
    vectors = np.round(np.dot(np.diag(box), np.linalg.inv(cell)))

    if np.round(abs(np.linalg.det(vectors))) == 0:
        raise _NoWholeRepetitionError(
            f"The box {tuple(float(b) for b in box)} holds no whole repetition of "
            "the atoms' cell along at least one direction (it is shorter than "
            "about half a period), so the periodicity cannot be preserved. Use a "
            "larger box, or cut the box out of the repeated structure (`cut_cell`, "
            "or `periodic=False` in a potential)."
        )

    return vectors


def _wrapped_supercell(atoms: Atoms, vectors: np.ndarray) -> Atoms:
    """
    The supercell of `atoms` with lattice vectors `vectors` (an integer matrix, in
    units of the lattice vectors of `atoms`), holding each atom once for every
    cell of `atoms` the supercell contains.

    Two lattice translations of `atoms` give the same atom in the supercell
    exactly when they differ by a lattice vector of the supercell. The
    translations are therefore sorted into |det(vectors)| classes by an integer
    key, which is exact, and one translation of each class is used for every atom.
    The images are wrapped into the supercell in its own fractional coordinates,
    so that no atom depends on which side of a face round-off puts it: a
    fractional coordinate within 1e-9 of 1 is 0. The result carries the per-atom
    arrays of `atoms`.
    """
    cell = np.array(atoms.cell)
    vectors = np.rint(vectors).astype(np.int64)
    newcell = vectors @ cell
    num_images = int(round(abs(np.linalg.det(vectors))))

    # adjugate * det = |det| * inverse(vectors), exactly, for an integer matrix
    adjugate = np.rint(np.linalg.inv(vectors) * np.linalg.det(vectors)).astype(np.int64)
    determinant = int(np.rint(np.linalg.det(vectors)))
    assert np.array_equal(vectors @ adjugate, determinant * np.eye(3, dtype=np.int64))

    corners = np.array(list(itertools.product((0, 1), repeat=3)), dtype=float)
    scaled_corners = np.linalg.solve(cell.T, (corners @ newcell).T).T
    lower = np.floor(scaled_corners.min(axis=0)).astype(int) - 1
    upper = np.ceil(scaled_corners.max(axis=0)).astype(int) + 1
    shifts = np.stack(
        np.meshgrid(*[np.arange(l, u) for l, u in zip(lower, upper)], indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)

    keys = (shifts @ adjugate) % abs(determinant)
    _, first = np.unique(keys, axis=0, return_index=True)
    shifts = shifts[np.sort(first)]
    # the parallelepiped of the supercell holds one translation of every class
    assert len(shifts) == num_images

    inverse = np.linalg.inv(newcell)
    fractional = (atoms.positions @ inverse)[:, None, :] + (
        (shifts @ adjugate) / determinant
    )
    fractional -= np.floor(fractional)
    fractional[np.isclose(fractional, 1.0, atol=1e-9, rtol=0.0)] = 0.0

    index = np.repeat(np.arange(len(atoms)), num_images)
    supercell = atoms[index]
    supercell.set_cell(newcell)
    supercell.positions[:] = fractional.reshape(-1, 3) @ newcell
    return supercell


def _cut_supercell(atoms: Atoms, vectors: np.ndarray, tolerance: float) -> Atoms:
    """
    The supercell of `atoms` with lattice vectors `vectors` (an integer matrix, in
    units of the lattice vectors of `atoms`), holding every atom once.

    `ase.build.cut` keeps the atoms whose scaled position in the supercell is in
    [-0.1 * tolerance, 1 - 0.1 * tolerance) and generates images only above the
    lower face. An atom whose image lies in the band below the upper face is
    therefore lost, because its image in the supercell is the one below the lower
    face: a scaled coordinate of -3.6e-16 wraps to 1 - 3.6e-16, and in a
    supercell of 100 A every atom within 0.1 A of an upper face is in the band.
    The number of atoms is checked, and the supercell is built by
    `_wrapped_supercell` when it is wrong, which leaves every cut that was right
    unchanged.
    """
    expected = len(atoms) * int(round(abs(np.linalg.det(vectors))))
    supercell = cut(
        atoms, a=vectors[0], b=vectors[1], c=vectors[2], tolerance=tolerance
    )
    if len(supercell) == expected:
        return supercell

    return _wrapped_supercell(atoms, vectors)


# A box that strains the atoms by more than this (a relative stretch of a supercell
# vector, or the cosine of an angle between two of them) is reported by
# `_warn_if_box_is_strained`.
BOX_STRAIN_WARNING_THRESHOLD = 1e-3

# The most repetitions of the cell along a lattice vector that `best_orthogonal_cell`
# and `orthogonalize_cell` try when no box is given.
_DEFAULT_BOX_MAX_REPETITIONS = 5

# Set while a builder is rebuilt from an existing one (a lazy block, a copy): the
# box, atoms given far outside a non-periodic cell, and the atoms of the unit of a
# crystal near its entrance or exit plane (CrystalPotential), were reported when the
# user gave them.
_box_strain_warning_suppressed = contextvars.ContextVar(
    "abtem_box_strain_warning_suppressed", default=False
)


@contextlib.contextmanager
def _box_strain_warning_silenced():
    """Construct builders inside this context to leave a box they were given
    unreported: it is reported where the user gave it."""
    token = _box_strain_warning_suppressed.set(True)
    try:
        yield
    finally:
        _box_strain_warning_suppressed.reset(token)


def _cell_in_plane_frame(cell, plane="xy") -> np.ndarray:
    """The cell as `orthogonalize_cell` sees it: small components zeroed and the
    axes permuted to `plane`."""
    cell = np.array(cell, dtype=float)
    cell[np.abs(cell) < 1e-6] = 0.0
    atoms = Atoms(cell=cell)
    if plane != "xy":
        atoms = rotate_atoms_to_plane(atoms, plane)
    return np.array(atoms.cell)


def _box_strain(cell, box, plane="xy") -> dict:
    """
    How `orthogonalize_cell` deforms the supercell of `cell` that fills `box`.

    Returns the lattice vectors of the supercell in units of the lattice vectors
    of the cell (`vectors`), the supercell vectors (`supercell`) and their
    lengths (`lengths`), the relative stretch of each onto the matching box length
    (`stretch`, box length over supercell length minus one), and the cosines of
    the angles between the supercell vectors (`cosines`, for the pairs (y, z),
    (x, z) and (x, y)), which the box makes right angles. A rotation of the
    supercell is not a strain and is not counted.

    Raises
    ------
    ValueError
        If the box holds no whole repetition of the cell along some direction.
    """
    cell = _cell_in_plane_frame(cell, plane)
    vectors = _box_repetitions(cell, box)
    supercell = vectors @ cell
    lengths = np.linalg.norm(supercell, axis=1)
    unit = supercell / lengths[:, None]
    cosines = np.array([unit[1] @ unit[2], unit[0] @ unit[2], unit[0] @ unit[1]])
    return {
        "vectors": vectors,
        "supercell": supercell,
        "lengths": lengths,
        "stretch": np.asarray(box, dtype=float) / lengths - 1.0,
        "cosines": cosines,
    }


def _stacklevel_outside_package() -> int:
    """The stack level of the first caller outside the abtem package."""
    package = os.path.dirname(os.path.abspath(__file__)) + os.sep
    frame, level = sys._getframe(1), 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(
        package
    ):
        frame, level = frame.f_back, level + 1
    return level


def _warn_if_box_is_strained(cell, box, plane="xy", default=False) -> None:
    """
    Raise a ValueError if `box` holds no whole repetition of `cell` (rotated to
    `plane`), and warn if the atoms are strained to fit it by more than
    `BOX_STRAIN_WARNING_THRESHOLD`: a stretch of a supercell vector, or a shear,
    the cosine of the angle between two supercell vectors, which the box turns into
    right angles. A box that is a whole supercell up to round-off is silent.

    If `default` is true, `box` is the one abTEM chose because none was given: the
    warning says so, names the ways to avoid the strain, and a box that holds no
    whole repetition, or a singular cell, is not an error here but silent: the
    potential reports it when it places the atoms, if it does.
    """
    try:
        strain = _box_strain(cell, box, plane)
    except (_NoWholeRepetitionError, np.linalg.LinAlgError):
        if default:
            return
        raise

    if _box_strain_warning_suppressed.get():
        return

    if (
        np.abs(strain["stretch"]).max() <= BOX_STRAIN_WARNING_THRESHOLD
        and np.abs(strain["cosines"]).max() <= BOX_STRAIN_WARNING_THRESHOLD
    ):
        return

    vectors = np.rint(strain["vectors"]).astype(int)
    if np.count_nonzero(vectors - np.diag(np.diag(vectors))) == 0:
        periods = f"{tuple(int(n) for n in np.diag(vectors))} periods along x, y, z"
    else:
        periods = f"the lattice vectors {vectors.tolist()} (rows: x, y, z)"

    degrees = np.degrees(np.arccos(strain["cosines"]))
    lengths = tuple(round(float(n), 6) for n in strain["lengths"])
    if np.abs(strain["cosines"]).max() <= BOX_STRAIN_WARNING_THRESHOLD:
        nearest = f"the supercell is {lengths} Å, the nearest box that needs no strain"
    else:
        nearest = f"the supercell vectors are {lengths} Å long and not at right angles"
    if default:
        opening = (
            f"The box {tuple(float(b) for b in box)} Å, which abTEM chose because "
            f"none was given (the closest orthogonal cell it finds with at most "
            f"{_DEFAULT_BOX_MAX_REPETITIONS} repetitions of the atoms' cell along "
            f"each lattice vector), is not a whole supercell of the atoms' cell, so "
            f"the atoms are strained onto it."
        )
        remedy = (
            " Pass a `box` that is a whole supercell of the atoms' cell, or repeat "
            "the atoms' cell so that an orthogonal supercell of at most "
            f"{_DEFAULT_BOX_MAX_REPETITIONS} repetitions exists."
        )
    else:
        opening = (
            f"The box {tuple(float(b) for b in box)} Å is not a whole supercell of "
            f"the atoms' cell, so the atoms are strained onto it."
        )
        remedy = ""
    warnings.warn(
        f"{opening} It is filled with {periods}; {nearest}. Stretch along x, y, z: "
        f"{', '.join(f'{100 * x:+.3f} %' for x in strain['stretch'])}. Angles "
        f"between the supercell vectors (y and z, x and z, x and y), which the "
        f"box turns into right angles: "
        f"{', '.join(f'{d:.3f}°' for d in degrees)} (shear, the cosine of the "
        f"angle: {', '.join(f'{c:.2e}' for c in strain['cosines'])}). A stretch "
        f"or shear above {BOX_STRAIN_WARNING_THRESHOLD:.1e} is reported.{remedy}",
        UserWarning,
        stacklevel=_stacklevel_outside_package(),
    )


def orthogonalize_cell(
    atoms: Atoms,
    max_repetitions: int = 5,
    return_transform: bool = False,
    return_transform_matrix: bool = False,
    allow_transform: bool = True,
    plane: str | tuple[tuple[float, float, float], tuple[float, float, float]] = "xy",
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    box: tuple[float, float, float] | None = None,
    tolerance: float = 0.01,
):
    """
    Make the cell of the given atoms orthogonal. This is accomplished by repeating the
    cell until lattice vectors are close to the three principal Cartesian directions.
    If the structure is not exactly orthogonal after the structure is repeated by a
    given maximum number, the remaining difference is made up by applying strain.

    Parameters
    ----------
    atoms : ase.Atoms
        The non-orthogonal atoms.
    max_repetitions : int
        The maximum number of repetitions allowed. Increase this to allow more
        repetitions and hence less strain.
    return_transform : bool
        If true, return the transformations that were applied to make the atoms
        orthogonal.
    allow_transform : bool
        If false no transformation is applied to make the cell orthogonal, hence a
        non-orthogonal cell may be returned.
    plane : str or two tuples of three float, optional
        The plane relative to the provided atoms mapped to `xy` plane of the potential,
        i.e. provided plane is perpendicular to the propagation direction. If given as a
        string, it must be a concatenation of two of `x`, `y` and `z`; the default value
        'xy' indicates that potential slices are cuts along the `xy`-plane of the atoms.
        The atoms are rotated to the plane, never mirrored, so for 'xz', 'yx' and
        'zy' the second axis is reversed (see
        `rotate_atoms_to_plane`). The plane may also be specified with two arbitrary
        3D vectors, which are mapped to the `x` and `y` directions of the potential,
        respectively. The length of the vectors has no influence. If the vectors are
        not perpendicular, the second vector is rotated in the plane to become
        perpendicular to the first. Providing a value of ((1., 0., 0.), (0., 1., 0.))
        is equivalent to providing 'xy'.
    plane : str or two tuples of three float, optional
        The plane relative to the provided atoms mapped to `xy` plane of the potential,
        i.e. provided plane is perpendicular to the propagation direction. If given as a
        string, it must be a concatenation of two of `x`, `y` and `z`; the default value
        'xy' indicates that potential slices are cuts along the `xy`-plane of the atoms.
        The atoms are rotated to the plane, never mirrored, so for 'xz', 'yx' and
        'zy' the second axis is reversed (see
        `rotate_atoms_to_plane`). The plane may also be specified with two arbitrary
        3D vectors, which are mapped to the `x` and `y` directions of the potential,
        respectively. The length of the vectors has no influence. If the vectors are
        not perpendicular, the second vector is rotated in the plane to become
        perpendicular to the first. Providing a value of ((1., 0., 0.), (0., 1., 0.))
        is equivalent to providing 'xy'.
    origin : three float, optional
        The origin relative to the provided atoms mapped to the origin of the potential.
        This is equivalent to translating the atoms. The default is (0., 0., 0.).
    box : three float, optional
        The extent of the potential in `x`, `y` and `z`. If not given this is determined
        from the atoms' cell. If the box size does not match an integer number of the
        atoms' supercell, an affine transformation may be necessary to preserve
        periodicity, determined by the `periodic` keyword. The box must hold at least
        one repetition of the atoms' cell along each direction (about half a period
        or more); the repetition is rounded to the nearest whole number, and the
        atoms are strained to fit the box.
    tolerance : float
        Determines what is defined as a plane. All atoms within a distance equal to
        tolerance [Å] from a given plane will be considered to belong to that plane.

    Returns
    -------
    atoms : ase.Atoms
        The orthogonal atoms.
    transform : tuple of arrays, optional
        The applied transform given as Euler angles (by default not returned).

    Raises
    ------
    ValueError
        If the box holds no whole repetition of the atoms' cell along some direction.
    """

    # Copy once, up front, rather than at each mutating call below. Three
    # separate ASE calls on `atoms` in this function mutate in place --
    # `set_cell`/`wrap` immediately below, `translate`/`wrap` when `origin`
    # is non-default, and `_snap_scaled_positions_to_cell_boundary` right
    # before `cut()` in the repeat-and-cut branch further down -- so copying
    # at only one of those call sites still leaves the others writing into
    # the caller's object.
    # apply a rotation of the cell made outside abTEM to the ADP tensors first
    atoms = _resolve_adp_frame(atoms).copy()

    cell = atoms.cell
    cell[np.abs(cell) < 1e-6] = 0.0
    atoms.set_cell(cell)
    atoms.wrap()

    if tuple(origin) != (0.0, 0.0, 0.0):
        atoms.translate(-np.array(origin))
        atoms.wrap()

    if plane != "xy":
        atoms = rotate_atoms_to_plane(atoms, plane)

    if box is None:
        box = tuple(best_orthogonal_cell(atoms.cell, max_repetitions=max_repetitions))

    assert box is not None

    if tuple(np.diag(atoms.cell)) == tuple(box):
        if is_cell_orthogonal(atoms.cell):
            if return_transform:
                return atoms, (np.zeros(3), np.ones(3), np.zeros(3))
            elif return_transform_matrix:
                return atoms, np.eye(3)
            else:
                return atoms

        # A non-orthogonal cell whose diagonal is its box -- a sheared cell, or
        # off-diagonal noise too small to change the box lengths -- goes through
        # the repeat-and-cut path below like any other non-orthogonal cell.

    if np.any(atoms.cell.lengths() < tolerance):
        raise RuntimeError("Cell vectors must have non-zero length.")

    _snap_scaled_positions_to_cell_boundary(atoms, tolerance)

    vectors = _box_repetitions(atoms.cell, box)

    atoms = _cut_supercell(atoms, vectors, tolerance)

    A = np.linalg.solve(atoms.cell.complete(), np.diag(box))

    if allow_transform:
        atoms.positions[:] = np.dot(atoms.positions, A)
        atoms.cell[:] = np.diag(box)
        _transform_per_atom_arrays(atoms, A)

    # elif not np.allclose(A, np.eye(3)):
    #    raise RuntimeError()

    if return_transform:
        rotation, scale, shear = decompose_affine_transform(A)
        return atoms, (np.array(rotation_matrix_to_euler(rotation)), scale, shear)
    elif return_transform_matrix:
        return atoms, A
    else:
        return atoms


def atoms_in_cell(
    atoms: Atoms,
    margin: SupportsFloat | tuple[float, float, float] = 0.0,
) -> Atoms:
    """
    Crop atoms outside the cell.

    Parameters
    ----------
    atoms : ase.Atoms
        Atoms to be cropped.
    margin : float or tuple of three floats
        Atoms that are outside the cell by this margin are not cropped (by default no
        margin).

    Returns
    -------
    cropped : ase.Atoms
        Cropped atoms.
    """
    if isinstance(margin, SupportsFloat):
        margin = (float(margin), float(margin), float(margin))

    scaled_positions = atoms.get_scaled_positions(wrap=False)
    scaled_margins = np.array(margin) / atoms.cell.lengths()

    # The interval is half-open, [-m, 1 + m), and the tolerance shifts *both*
    # ends down so that it stays a period long. With it on the lower end only,
    # float noise from a rotation or orthogonalisation -- an atom at -3e-17
    # and its periodic image at 1 - 1e-16 -- kept both copies, and a
    # non-periodic cut of hcp Mg held 8 atoms where its cell has 4.
    mask = np.all(scaled_positions >= (-scaled_margins - 1e-12)[None], axis=1) * np.all(
        scaled_positions < (1 + scaled_margins - 1e-12)[None], axis=1
    )

    atoms = atoms[mask]
    return atoms


def cut_cell(
    atoms: Atoms,
    cell: tuple[float, float, float] | None = None,
    plane: str | tuple[tuple[float, float, float], tuple[float, float, float]] = "xy",
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    margin: float | tuple[float, float, float] = 0.0,
) -> Atoms:
    """
    Fit the given atoms into a given cell by cropping atoms that are outside the cell,
    ignoring periodicity. If the given atoms do not originally fill the cell, they are
    first repeated until they do, also when some of them lie outside the cell.

    Parameters
    ----------
    atoms : ase.Atoms
        Atoms to be fit.
    cell : tuple of floats, optional
        Cell to be fit into. By default the best orthogonal cell of the atoms' cell
        after it is rotated into `plane`.
    plane : str or tuple of tuples
        Plane to be rotated into given as either a string or two tuples (by default `xy`
        which results in no rotation for a standardized cell).
    origin : tuple of floats
        Offset of the origin for the given cell with respect to the original cell.
    margin : float or tuple of three floats
        Atoms that are outside the cell by this margin are not cropped (by default no
        margin).

    Returns
    -------
    cut : ase.Atoms
       Atoms fit into the cell.
    """
    if isinstance(margin, SupportsFloat):
        margin = (float(margin), float(margin), float(margin))

    # apply a rotation of the cell made outside abTEM to the ADP tensors first
    atoms = _resolve_adp_frame(atoms).copy()
    if not np.all(np.isclose(origin, (0.0, 0.0, 0.0))):
        atoms.positions[:] = atoms.positions - origin
        atoms.wrap()

    atoms = rotate_atoms_to_plane(atoms, plane)

    if cell is None:
        cell = tuple(best_orthogonal_cell(atoms.cell))

    new_cell = np.diag(np.array(cell) + 2 * np.array(margin))
    new_cell = np.dot(atoms.cell.scaled_positions(new_cell), atoms.cell)

    scaled_margin = atoms.cell.scaled_positions(np.diag(margin))
    scaled_margin = np.sign(scaled_margin) * (np.ceil(np.abs(scaled_margin)))

    scaled_corners_new_cell = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ]
    )

    corners = np.dot(scaled_corners_new_cell, new_cell)
    scaled_corners = np.linalg.solve(atoms.cell.T, corners.T).T
    repetitions = np.ceil(np.ptp(scaled_corners, axis=0)).astype("int") + 1
    floor_min = np.floor(scaled_corners.min(axis=0))

    new_atoms = atoms * repetitions

    center_translate = np.dot(floor_min, atoms.cell)
    margin_translate = atoms.cell.cartesian_positions(scaled_margin).sum(0)

    new_atoms.positions[:] += center_translate - margin_translate

    new_atoms.cell = cell
    new_atoms = atoms_in_cell(new_atoms, margin=margin)

    # The repetitions are the lattice shifts [first, first + repetitions). They reach
    # every image in the region kept of an atom given in the cell, except in a
    # non-orthogonal cell with a margin, and at a face within rounding. They miss
    # those of an atom given outside the cell. Those images are placed directly, at
    # the lattice shifts the region kept needs, and follow the atoms of the
    # repetitions, which are as they would be without them. Their number is set by
    # the box, not by how far outside the cell the atom is.
    first = floor_min - scaled_margin.sum(0)
    # The region kept is the one `atoms_in_cell` keeps, which allows 1e-12 of the box
    # length at both faces of the box.
    kept = scaled_corners - np.linalg.solve(
        atoms.cell.T, np.array(margin) + 1e-12 * np.array(cell)
    )
    scaled_positions = atoms.get_scaled_positions(wrap=False)
    unreached = np.flatnonzero(
        np.any(
            (scaled_positions < kept.max(axis=0) - first - repetitions)
            | (scaled_positions >= kept.min(axis=0) - first + 1),
            axis=1,
        )
    )
    # The region kept spans fewer than `repetitions` shifts along each axis.
    steps = np.indices(repetitions).reshape(3, -1).T
    shifts = np.ceil(kept.min(axis=0) - scaled_positions[unreached])[:, None] + steps
    shifts = shifts.reshape(-1, 3)
    reached = np.all((shifts >= first) & (shifts < first + repetitions), axis=1)
    missed = atoms[np.repeat(unreached, len(steps))[~reached]]
    missed.positions[:] += np.dot(shifts[~reached], atoms.cell)
    missed.cell = cell
    new_atoms.extend(atoms_in_cell(missed, margin=margin))

    # new_atoms = wrap_with_tolerance(new_atoms)
    # The box is a new cell in the same frame.
    _record_adp_frame(new_atoms)
    return new_atoms


def _min_circumscribed_radius(box: np.ndarray) -> float:
    return np.linalg.norm(box) / 2


def _transform_positions(basis: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Fractional coordinates of `positions` in the given (not necessarily
    orthogonal) `basis`."""
    return np.linalg.solve(basis.T, positions.T).T


def _box_corners(size: tuple[float, float, float]) -> np.ndarray:
    """The eight corners of an axis-aligned box of the given size, one corner at
    the origin."""
    size = np.asarray(size, dtype=float)
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [size[0], 0.0, 0.0],
            [0.0, size[1], 0.0],
            [0.0, 0.0, size[2]],
            [size[0], size[1], 0.0],
            [size[0], 0.0, size[2]],
            [0.0, size[1], size[2]],
            [size[0], size[1], size[2]],
        ]
    )


def _repeated_lattice(
    cell: np.ndarray, repetitions: tuple[int, int, int]
) -> np.ndarray:
    """Lattice points (i.e. cell-origin repetitions) at every integer index from 0
    up to `repetitions` (inclusive) along each of the three cell vectors."""
    xyz = tuple(np.linspace(0, n, n + 1) for n in repetitions)
    x, y, z = np.meshgrid(*xyz, indexing="ij")
    indices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    return _transform_positions(np.linalg.inv(cell), indices)


def _mask_box(positions: np.ndarray, box: np.ndarray) -> np.ndarray:
    return np.all((positions >= 0) & (positions < box), axis=1)


def _center_positions_in_box(positions: np.ndarray, box: np.ndarray) -> np.ndarray:
    return positions - positions.mean(0) + np.asarray(box) / 2


def _rotate_positions(
    positions: np.ndarray, angle: float, center: np.ndarray | None = None
) -> np.ndarray:
    """Rotate `positions` by `angle` [rad] about the z-axis, about `center`
    (default the origin)."""
    if center is None:
        center = np.zeros(3)
    R = euler_to_rotation(angle, 0.0, 0.0, axes="zxz")
    return (positions - center) @ R.T + center


def _tilt_rotation_matrix(angle: float, rotation_axis: float = 0.0) -> np.ndarray:
    """The rotation matrix for tilting by `angle` [deg] about an axis at azimuth
    `rotation_axis` [deg] about `z`, without any net rotation about `z` -- the
    zxz Euler sequence `(rotation_axis, angle, -rotation_axis)` that
    :mod:`abtem.rotation_series` rotates a crystallite with."""
    return euler_to_rotation(
        np.deg2rad(rotation_axis),
        np.deg2rad(angle),
        -np.deg2rad(rotation_axis),
        axes="zxz",
    )


def _disk_range_mask(
    positions: np.ndarray,
    box: np.ndarray,
    rotation_range: tuple[float, float],
    rotation_axis: float,
    margin: float,
) -> np.ndarray:
    """Boolean mask selecting which rows of `positions` (an (N, 3) array, in the
    box frame, relative to the box center) land inside `box` (grown by `margin`
    on each side) after tilting by at least one angle in `rotation_range` [deg]
    about the axis at azimuth `rotation_axis` [deg] -- with the same rotation,
    about the same center, as :func:`abtem.rotation_series.rotated_atoms_ensemble`
    applies. This is the exact condition for an atom to be able to appear
    inside the box for some angle in the range, for any cell and any axis
    azimuth, so restricting to it never drops an atom a rotation step could
    actually need.

    (It used to test only the (y, z) cross-section against `box`'s y and z
    sizes, in the frame before the azimuth rotation -- right for an axis along
    `x`, but for any other azimuth the box's cross-section perpendicular to the
    axis is wider than its y size, and atoms near its corners were dropped.)"""
    theta_min, theta_max = sorted(rotation_range)
    # Fine enough that even a rotation series with hundreds of steps samples
    # this range far more coarsely than this mask does, so no angle actually
    # used in a real rotation series can fall in the gap between two of
    # these samples and be missed.
    n_samples = max(2, int(np.ceil((theta_max - theta_min) / 0.01)) + 1)
    half = np.asarray(box, dtype=float) / 2 + margin

    survives = np.zeros(len(positions), dtype=bool)
    for theta in np.linspace(theta_min, theta_max, n_samples):
        candidates = np.flatnonzero(~survives)
        rotated = positions[candidates] @ _tilt_rotation_matrix(theta, rotation_axis).T
        survives[candidates] = np.all(np.abs(rotated) <= half, axis=1)
    return survives


def _disk_lattice_points(
    cell: np.ndarray,
    box: tuple[float, float, float],
    rotation_axis: float = 0.0,
    rotation_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """Lattice points (cell-origin repetitions) filling a cylinder along `x`
    inscribed in `box`, pre-rotated about `z` by `-rotation_axis` so that
    rotating the result *back* by `rotation_axis` about `z` leaves it inscribed
    in `box` again -- i.e. the points that survive rotating the crystal about the
    axis at that azimuth and cropping back to `box`. If `rotation_range` is
    given, restricts to points that survive only rotating by an angle within
    that range about `x`, rather than by any angle -- see `cut_disk`."""
    rotation_axis = -np.deg2rad(rotation_axis)
    box = np.asarray(box, dtype=float)
    margin = np.linalg.norm(cell)

    width = np.linalg.norm(box[:2]) + 2 * margin
    height = np.linalg.norm(box) + margin
    large_box = np.array((width, height, height))

    # Count the repetitions with the cell rotated exactly as the lattice is
    # below (by -rotation_axis). Counting them with the opposite rotation, as
    # this used to (inherited from py3DED's make_lattice_disk), only covers the
    # large box when the cell's projected extents are the same for +/- the
    # azimuth -- true for a cubic cell, not e.g. for a hexagonal one, whose
    # lattice then fell short of a corner of the large box: the disk lost a
    # chunk, its axis was skewed, and after tilting the box was left partly
    # empty near its entrance and exit faces.
    rotated_cell = _rotate_positions(cell, -rotation_axis)
    transformed_corners = _transform_positions(rotated_cell, _box_corners(large_box))
    repetitions = np.ceil(np.ptp(transformed_corners, axis=0)).astype(int)

    lattice = _repeated_lattice(cell, tuple(repetitions))
    lattice = _rotate_positions(lattice, -rotation_axis)

    lattice = _center_positions_in_box(lattice, large_box)
    lattice = lattice[_mask_box(lattice, large_box)]

    lattice = lattice - lattice.mean(0)
    if rotation_range is None:
        lattice = lattice[np.linalg.norm(lattice[:, 1:], axis=-1) < height / 2]
        lattice = _center_positions_in_box(lattice, box)
    else:
        # Unlike the full-circle mask above (deliberately oversized, so it
        # tolerates the candidates not being exactly box-centered yet), the
        # range mask is a tight fit: box-center the candidates, put them in the
        # box frame, and keep those the tilt itself carries into the box.
        centered = _center_positions_in_box(lattice, box)
        boxed = _rotate_positions(centered, rotation_axis, center=box / 2)
        mask = _disk_range_mask(
            boxed - box / 2, box, rotation_range, -np.rad2deg(rotation_axis), margin
        )
        lattice = boxed[mask]

    if rotation_range is None:
        lattice = _rotate_positions(lattice, rotation_axis, center=box / 2)
    lattice = lattice - cell.sum(0) / 2
    return lattice


def _ball_lattice_points(
    cell: np.ndarray, box: tuple[float, float, float]
) -> np.ndarray:
    """Lattice points (cell-origin repetitions) filling a ball inscribed in
    `box`."""
    box = np.asarray(box, dtype=float)
    radius = _min_circumscribed_radius(box)

    margin = np.linalg.norm(cell.sum(0)) / 2
    size = 2 * (radius + margin)

    transformed_corners = _transform_positions(cell, _box_corners((size, size, size)))
    repetitions = np.ceil(np.ptp(transformed_corners, axis=0)).astype(int)

    lattice = _repeated_lattice(cell, tuple(repetitions))
    lattice = lattice - lattice.mean(0)
    lattice = lattice[np.linalg.norm(lattice, axis=-1) < radius]

    lattice = _center_positions_in_box(lattice, box) - cell.sum(0) / 2
    return lattice


def _finite_crystal_from_lattice_points(
    atoms: Atoms, points: np.ndarray, box: tuple[float, float, float]
) -> Atoms:
    """Broadcast the atomic basis of `atoms`, with its per-atom arrays such as ADP
    tensors and magnetic moments, onto each of `points`. `box` is set
    as the returned structure's cell -- not because the crystallite is actually
    periodic, but because downstream potential-building (e.g. `Potential`) uses
    the cell to size the simulation domain around the finite structure."""
    # apply a rotation of the cell made outside abTEM to the ADP tensors first
    atoms = _resolve_adp_frame(atoms)
    positions = (points[:, None] + atoms.positions[None]).reshape(-1, 3)
    numbers = np.tile(atoms.numbers, len(points))
    crystal = Atoms(numbers, positions=positions, cell=box, pbc=True)
    for name, array in atoms.arrays.items():
        if name not in ("numbers", "positions"):
            repeats = (len(points),) + (1,) * (array.ndim - 1)
            crystal.set_array(name, np.tile(array, repeats))
    _record_adp_frame(crystal)
    return crystal


def cut_disk(
    atoms: Atoms,
    box: tuple[float, float, float],
    rotation_axis: float = 0.0,
    rotation_range: tuple[float, float] | None = None,
) -> Atoms:
    """
    Cut a disk-shaped finite crystallite out of a periodic structure, inscribed in
    a box. Unlike :func:`cut_cell`, the result is *not* periodic: it is meant as a
    finite, non-periodic nanocrystal or particle, e.g. for a tilt/rotation series
    simulation, where the disk shape (a cylinder along `x`) makes a similar amount
    of material survive cropping back to `box` after rotating the crystal about
    an axis at the given azimuth, compared to a plain box that would leave gaps
    at the corners once rotated.

    Parameters
    ----------
    atoms : ase.Atoms
        The periodic unit cell to cut the disk from.
    box : tuple of three floats
        Size of the box the disk is inscribed in, in `x`, `y` and `z` [Å]. `x` is
        the disk's axis (the intended rotation axis); the disk fills the `y`-`z`
        cross-section.
    rotation_axis : float, optional
        Azimuthal angle about `z` (i.e. in the `x`-`y` plane), in degrees, that
        the crystal is intended to later be rotated about (default is 0.0).
        Choose this to match that rotation so a large fraction of the disk
        survives being cropped back to `box` afterwards.
    rotation_range : tuple of two floats, optional
        If a rotation (tilt) series is only ever going to rotate the crystal
        about `x` within this angular range [deg] (e.g. `(0, 45)`), restrict
        the disk to just the atoms that can appear inside `box` for some
        angle in that range, instead of sizing it to survive an arbitrary
        angle. By default (`None`), the disk survives rotation to any angle,
        which for a box whose `z` extent is much larger than its `y` extent
        (a thick sample) requires a disk far larger than the box itself, most
        of which is only ever needed for angles outside a limited tilt
        series. This is an exact restriction, not an approximation: every
        atom kept can still appear inside the box for some angle in the
        range, and none that can are ever dropped.

    Returns
    -------
    disk : ase.Atoms
        The disk-shaped, non-periodic crystallite, centered on the origin.
    """
    points = _disk_lattice_points(
        np.asarray(atoms.cell), box, rotation_axis, rotation_range
    )
    return _finite_crystal_from_lattice_points(atoms, points, box)


def cut_ball(atoms: Atoms, box: tuple[float, float, float]) -> Atoms:
    """
    Cut a ball-shaped finite crystallite out of a periodic structure, inscribed in
    a box. Unlike :func:`cut_disk`, the ball shape is invariant under rotation
    about any axis, at the cost of discarding more atoms for the same box (a ball
    inscribed in a box has a smaller volume than the box itself).

    Parameters
    ----------
    atoms : ase.Atoms
        The periodic unit cell to cut the ball from.
    box : tuple of three floats
        Size of the box the ball is inscribed in, in `x`, `y` and `z` [Å].

    Returns
    -------
    ball : ase.Atoms
        The ball-shaped, non-periodic crystallite, centered on the origin.
    """
    points = _ball_lattice_points(np.asarray(atoms.cell), box)
    return _finite_crystal_from_lattice_points(atoms, points, box)


def wrap_and_snap_atoms(atoms: Atoms, copy: bool = True) -> Atoms:
    """Wrap atoms into their cell by modulo, snapping the boundary cases to zero.

    Wrapping is by ``np.mod`` rather than ``Atoms.wrap``, because ``wrap`` is a
    **no-op along any axis where ``pbc`` is False** -- which is ASE's default
    for a hand-built ``Atoms`` and what every ``ase.build.*(vacuum=...)`` slab
    carries. The slicing this feeds models an infinite-projection potential
    that is periodic in all three directions whatever the ``Atoms`` object
    declares, so the bin index must be taken modulo the cell regardless.

    Using ``wrap`` here was actively harmful for those inputs: it left
    out-of-cell positions untouched, and the boundary snapping below then saw
    arbitrarily large values rather than near-boundary ones and moved them to
    zero -- teleporting an atom instead of wrapping it.

    The snap itself is still needed: positions land in ``[0, L)``, and the
    ``SliceIndexedAtoms`` bin edges are nudged down by 1e-12, so anything in
    ``(L - 1e-12, L)`` would fall outside every bin and be dropped. The same
    applies in x and y, where a value a hair below ``L`` puts the atom's FFT
    peak at the wrong position.

    Idempotent, and the caller's ``Atoms`` is not modified unless ``copy`` is
    False.

    Parameters
    ----------
    atoms : Atoms
        Atoms to wrap. Not modified unless ``copy`` is False.
    copy : bool, optional
        If False, wrap in place. Only for callers that own ``atoms``.
    """
    cell = np.diag(np.array(atoms.cell))

    positions = atoms.positions
    if positions.size == 0 or not np.all(cell > 0.0):
        # A degenerate cell is reported better by the caller's own validation
        # than by a modulo-by-zero here.
        return atoms

    if np.all((positions >= 0.0) & (positions < cell - 1e-10)):
        return atoms

    if copy:
        atoms = atoms.copy()

    np.mod(atoms.positions, cell, out=atoms.positions)

    for ax in range(3):
        length = cell[ax]
        atoms.positions[atoms.positions[:, ax] > length - 1e-10, ax] = 0.0
        atoms.positions[np.abs(atoms.positions[:, ax]) < 1e-10, ax] = 0.0

    return atoms


def _pad_images(margin: float, length: float) -> int:
    """The number of cell lengths `pad_atoms` repeats a cell to each side."""
    return int(np.ceil(margin / length))


def _wrap_far_atoms(
    atoms: Atoms, margins: tuple[float, float, float], directions: str = "xy"
) -> None:
    """
    Wrap into the cell, in place, the atoms that `pad_atoms` would not keep with all
    their images, along the given directions.

    `pad_atoms` repeats the cell `_pad_images` times to each side and crops to the
    margin. The images of an atom given outside the cell are all in the repetitions
    only up to the distance they reach less the margin, and the atom itself is kept
    only up to the margin. Wrapping the atoms further out, by whole cell lengths,
    leaves the periodic structure unchanged. An atom closer to the cell is not moved.

    Parameters
    ----------
    atoms : ase.Atoms
        The atoms to wrap, with an orthogonal cell.
    margins : tuple of three floats
        The padding margin along `x`, `y` and `z`.
    directions : str
        The directions to wrap along, as for `pad_atoms`.
    """
    for direction in directions:
        axis = "xyz".index(direction)
        length = atoms.cell[axis, axis]
        reach = _pad_images(margins[axis], length) * length
        slack = min(reach - margins[axis], margins[axis])
        positions = atoms.positions[:, axis]
        far = (positions < -slack) | (positions >= length + slack)
        positions[far] = np.mod(positions[far], length)


def pad_atoms(
    atoms: Atoms,
    margins: SupportsFloat | tuple[float, float, float],
    directions: str = "xyz",
) -> Atoms:
    """
    Repeat the atoms in the given directions, retaining only the repeated atoms
    within the margin distance from the cell boundary.

    Atoms are cropped only along the directions that were repeated. Along any other
    direction, including a padded direction with a zero margin, every atom is kept,
    even one outside the cell.

    Parameters
    ----------
    atoms: ase.Atoms
        The atoms that should be padded.
    margins: one or tuple of three floats
        The padding margin. Can be specified either as a single value for all
        directions, or three separate values for `x`, `y` and `z`.
    directions : str
        The directions to pad the atoms as a concatenation of one or more of `x`, `y`
        and `z` for each of the principal directions.

    Returns
    -------
    padded : ase.Atoms
        Padded atoms.
    """

    # if not is_cell_orthogonal(atoms):
    #    raise RuntimeError('The cell of the atoms must be orthogonal.')

    if isinstance(margins, SupportsFloat):
        margins = (float(margins),) * 3

    # Indexed by axis, not by position in `directions`: a margin per direction
    # used to be paired with `directions` by zip, so (m,) with "z" gave z the
    # margin m and a full (mx, my, mz) with "z" gave z mx.
    margins = tuple(float(margin) for margin in margins)
    if len(margins) != 3:
        raise ValueError(
            "margins must be one value or three values for x, y and z, "
            f"not {len(margins)}"
        )

    atoms = atoms.copy()
    old_cell = atoms.cell.copy()

    axes = [{"x": 0, "y": 1, "z": 2}[direction] for direction in directions]

    reps = [1, 1, 1]
    for axis in axes:
        reps[axis] = 1 + 2 * _pad_images(margins[axis], atoms.cell[axis, axis])

    if not any([rep > 1 for rep in reps]):
        return atoms

    atoms = atoms * reps
    atoms.positions[:] -= old_cell.sum(axis=0) * [rep // 2 for rep in reps]
    atoms.cell = old_cell

    # Crop only along the repeated axes: the crop is there to trim the images
    # just added. Along any other axis it can only remove original atoms, and a
    # non-periodic potential holds those unwrapped -- an atom displaced out of
    # the cell before it reached the potential (frozen phonons iterated by
    # hand, an MD snapshot) was dropped here and lost its whole contribution,
    # where the same displacement applied by the potential after padding was
    # kept. An infinite margin disables atoms_in_cell along that axis.
    crop_margins = tuple(
        float(margins[axis]) if reps[axis] > 1 else np.inf for axis in range(3)
    )
    return atoms_in_cell(atoms, crop_margins)


# ---------------------------------------------------------------------------
# Per-atom property validation (also used by the Bloch wave DWF calculation)
# ---------------------------------------------------------------------------

AtomProperties = Union[
    float,
    np.ndarray,
    dict[str, float],
    dict[str, tuple[float, ...]],
    dict[str, np.ndarray],
    Sequence[float],
]


def _ensure_all_values_are_tuples(
    props: dict[Any, Any],
) -> TypeGuard[Dict[str, tuple[float | int, ...]]]:
    return all(isinstance(value, tuple) for value in props.values())


def _all_keys_are_ints(props: dict[Any, Any]) -> TypeGuard[dict[int, Any]]:
    return all(isinstance(key, int) for key in props.keys())


def atom_property_dict_to_atom_property_array(
    atoms: Atoms, props: dict[str, np.ndarray]
) -> np.ndarray:
    dtype = get_dtype(complex=False)
    n = next(iter(props.values())).shape
    array = np.zeros((len(atoms.numbers),) + n, dtype=dtype)
    for unique in np.unique(atoms.numbers):
        array[atoms.numbers == unique] = np.array(
            props[chemical_symbols[unique]], dtype=dtype
        )
    return array


def validate_per_atom_property(
    atoms: Atoms,
    props: AtomProperties,
    return_array: bool = False,
) -> np.ndarray | dict[str, np.ndarray]:
    """Validate and normalise a per-atom scalar or vector property.

    Parameters
    ----------
    atoms : Atoms
    props : float, dict, or array-like
        A single value for all atoms, a dict keyed by symbol or atomic number,
        or a sequence with one entry per atom.
    return_array : bool
        If True, always return a flat ndarray rather than a dict.
    """
    atomic_numbers = np.unique(atoms.numbers)
    unique_symbols = [chemical_symbols[number] for number in atomic_numbers]

    validated_props: np.ndarray | dict[str, np.ndarray]
    dtype = get_dtype(complex=False)

    if isinstance(props, Number):
        validated_props = {
            symbol: np.array(props, dtype=dtype) for symbol in unique_symbols
        }
    elif isinstance(props, dict):
        if _all_keys_are_ints(props):
            validated_props = {
                chemical_symbols[key]: np.array(value) for key, value in props.items()
            }
        elif not all(isinstance(key, str) for key in props.keys()):
            raise RuntimeError(
                "Keys in the properties dictionary must be either all "
                "atomic numbers or all chemical symbols."
            )

        if not set(unique_symbols).issubset(set(props.keys())):
            raise RuntimeError(
                "Property must be provided for all atomic species."
                f" symbols: {unique_symbols}, keys: {props.keys()}"
            )

        if _ensure_all_values_are_tuples(props):
            first_attr = next(iter(props.values()))
            if not all(len(attr) == len(first_attr) for attr in props.values()):
                raise RuntimeError("All values must have the same length.")

        validated_props = {
            symbol: np.array(value, dtype=dtype) for symbol, value in props.items()
        }
    elif isinstance(props, (list, tuple, np.ndarray)):
        validated_props = np.array(props, dtype=dtype)
        if len(props) != len(atoms):
            raise RuntimeError("Property must be provided for all atoms.")
    else:
        raise ValueError("Invalid type for `props`.")

    if return_array and isinstance(validated_props, dict):
        return atom_property_dict_to_atom_property_array(atoms, validated_props)

    return validated_props


def _warn_if_per_axis_sigmas(anisotropic: bool, stacklevel: int = 3) -> None:
    """Deprecate standard deviations given along the Cartesian axes for the
    structure factors, where they have no crystallographic meaning in a skewed
    cell. Frozen phonons keep them, as displacements along the axes of the atoms."""
    if anisotropic:
        warnings.warn(
            "Standard deviations along the Cartesian axes, (sigma_x, sigma_y, "
            "sigma_z), are deprecated for the structure factors: they have no "
            "crystallographic meaning in a skewed cell. Give ADP tensors instead, "
            "for example "
            "abtem.adp.set_adp(atoms, {'Si': (u_xx, u_yy, u_zz)}, cartesian=True) "
            "with u = sigma**2 [Å²], or crystallographic U^ij without "
            "cartesian=True.",
            FutureWarning,
            stacklevel=stacklevel,
        )


def validate_sigmas(
    atoms: Atoms, sigmas: AtomProperties, return_array: bool = False
) -> tuple[np.ndarray | dict[str, np.ndarray], bool]:
    """Validate displacement standard deviations and detect anisotropy.

    Parameters
    ----------
    atoms : Atoms
    sigmas : AtomProperties
        Isotropic: a single float, per-element dict of floats, or length-N array.
        Anisotropic: a 3-tuple of floats (identical for all atoms), a per-element
        dict of 3-tuples/arrays, or an (N, 3) array.
    return_array : bool
        If True, always return a flat ndarray rather than a dict.

    Returns
    -------
    validated_sigmas : ndarray or dict
    anisotropic : bool
    """
    # A plain 3-tuple of scalars means the same anisotropic sigma for every atom.
    # Promote it to a per-element dict so the general validator handles it correctly.
    if (
        isinstance(sigmas, tuple)
        and len(sigmas) == 3
        and all(isinstance(v, (int, float, np.floating)) for v in sigmas)
    ):
        unique_symbols = [chemical_symbols[n] for n in np.unique(atoms.numbers)]
        sigmas = {symbol: sigmas for symbol in unique_symbols}

    validated_sigmas = validate_per_atom_property(atoms, sigmas, return_array=return_array)

    if isinstance(validated_sigmas, dict):
        sigmas_array = next(iter(validated_sigmas.values()))
        anisotropic = np.asarray(sigmas_array).shape == (3,)
    else:
        if (
            validated_sigmas.shape
            and len(validated_sigmas.shape) == 2
            and validated_sigmas.shape[-1] == 3
        ):
            anisotropic = True
        elif len(validated_sigmas.shape) < 2:
            anisotropic = False
        else:
            raise RuntimeError("Anisotropic displacements must be given as three values.")

    return validated_sigmas, anisotropic


_8PI2 = 8 * np.pi**2


def sigma_to_B(
    sigma: float | np.ndarray,
) -> float | np.ndarray:
    """Convert displacement standard deviation to crystallographic B-factor.

    The B-factor (also called the Debye-Waller factor or temperature factor) is
    related to the r.m.s. displacement sigma by B = 8π²σ².

    Parameters
    ----------
    sigma : float or ndarray
        Displacement standard deviation [Å]. Accepts scalars, (3,) arrays for
        anisotropic displacements (Bx, By, Bz), or any broadcastable shape.

    Returns
    -------
    float or ndarray
        B-factor [Å²].
    """
    return _8PI2 * np.asarray(sigma) ** 2


def B_to_sigma(
    B: float | np.ndarray,
) -> float | np.ndarray:
    """Convert crystallographic B-factor to displacement standard deviation.

    The r.m.s. displacement sigma is related to the B-factor by σ = sqrt(B / (8π²)).

    Parameters
    ----------
    B : float or ndarray
        B-factor [Å²]. Accepts scalars, (3,) arrays for anisotropic displacements,
        or any broadcastable shape.

    Returns
    -------
    float or ndarray
        Displacement standard deviation [Å].
    """
    return np.sqrt(np.asarray(B) / _8PI2)
