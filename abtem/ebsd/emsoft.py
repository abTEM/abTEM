"""Write reference patterns in EMsoft's EBSD master pattern format.

EMsoft master pattern files are read by EMsoft and kikuchipy, among others. The
file holds the pattern on a square Lambert grid. It carries no Monte Carlo
background, energy spectrum or depth distribution.

EMsoft stores lengths in nanometres: lattice parameters in nm and Debye-Waller
factors in nm².
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np
from ase import Atoms
from ase.cell import Cell

from abtem.adp import get_adp
from abtem.ebsd.measurements import (
    SparseProjectionWarning,
    SphericalPattern,
    _lambert_grid,
)
from abtem.ebsd.orientations import _spglib_errors
from abtem.ebsd.projections import SquareLambertProjection, validate_projection

__all__ = ["write_emsoft_master_pattern"]

#: The Debye-Waller factor of a site without ADPs [nm²].
_DEFAULT_DEBYE_WALLER = 0.005

#: EMsoft's integer code for each crystal system, by space group number.
_CRYSTAL_SYSTEMS = [
    (2, 7),  # triclinic
    (15, 6),  # monoclinic
    (74, 3),  # orthorhombic
    (142, 2),  # tetragonal
    (167, 5),  # trigonal
    (194, 4),  # hexagonal
    (230, 1),  # cubic
]


def _string(value: str) -> np.ndarray:
    """A one-element byte-string array, as Fortran writes character data."""
    return np.array([value.encode()], dtype=f"S{len(value) + 1}")


def _scalar(value, dtype) -> np.ndarray:
    """A one-element array, as EMsoft stores scalars.

    Readers index them as ``dataset[:][0]``, which fails on an HDF5 scalar.
    """
    return np.array([value], dtype=dtype)


def _crystal_system(space_group: int) -> int:
    for maximum, code in _CRYSTAL_SYSTEMS:
        if space_group <= maximum:
            return code
    raise ValueError(f"space group must be between 1 and 230, got {space_group}")


def _field(dataset, name: str):
    """spglib >= 2.5 returns a dataclass, older versions a dict."""
    if isinstance(dataset, dict):
        return dataset[name]
    return getattr(dataset, name)


def _emsoft_frame(lattice: np.ndarray) -> np.ndarray:
    """The rotation into EMsoft's Cartesian frame of a lattice.

    EMsoft builds the frame from the lattice parameters alone: ``a`` along
    ``x`` and ``b`` in the ``xy``-plane. The rows of the returned matrix are
    its axes, in the frame `lattice` is given in.
    """
    a, b = np.asarray(lattice[0], dtype=float), np.asarray(lattice[1], dtype=float)
    x = a / np.linalg.norm(a)
    z = np.cross(a, b)
    z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z])


def _conventional_cell(
    atoms: Atoms, space_group: Optional[int]
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Space group, conventional lattice, and the symmetry-unique sites.

    EMsoft expects the lattice in the space group's conventional setting and
    only the asymmetric unit of sites, while ``ase.build.bulk``, for example,
    returns a primitive cell.

    Returns
    -------
    space_group, lattice, scaled_positions, numbers
    rotation : np.ndarray
        The rotation taking a direction in the frame of `atoms` to EMsoft's
        frame of the written lattice. Standardizing the cell may rotate it, or
        change the setting of its axes.
    site_of_atom : np.ndarray
        The site that each atom of `atoms` is equivalent to.
    """
    if space_group is not None and not 1 <= int(space_group) <= 230:
        raise ValueError(f"space group must be between 1 and 230, got {space_group}")

    try:
        import spglib
    except ImportError as error:
        if space_group is None:
            raise ValueError(
                "the space group could not be determined because spglib could not "
                "be imported; pass space_group=... explicitly or install spglib"
            ) from error
        warnings.warn(
            f"spglib could not be imported ({error}), so the cell is written as "
            "given rather than in the conventional setting of the space group; "
            "this may disagree with the space group number recorded alongside it"
        )
        lattice = np.asarray(atoms.cell[:], dtype=float)
        return (
            space_group,
            lattice,
            np.asarray(atoms.get_scaled_positions(), dtype=float),
            np.asarray(atoms.numbers, dtype=int),
            _emsoft_frame(lattice),
            np.arange(len(atoms)),
        )

    def dataset_of(cell):
        with warnings.catch_warnings():
            # spglib warns about its own internal error handling
            warnings.simplefilter("ignore", DeprecationWarning)
            try:
                return spglib.get_symmetry_dataset(cell)  # type: ignore[arg-type]
            except _spglib_errors():
                return None

    given = dataset_of((atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers))
    if given is None:
        raise ValueError(
            "spglib could not standardize the cell; pass space_group=... and "
            "supply an already conventional cell"
        )
    lattice = np.asarray(_field(given, "std_lattice"), dtype=float)
    positions = np.asarray(_field(given, "std_positions"), dtype=float)
    numbers = np.asarray(_field(given, "std_types"), dtype=int)
    # from the frame of the given cell to that of the idealized standard one
    idealization = np.asarray(_field(given, "std_rotation_matrix"), dtype=float)

    dataset = dataset_of((lattice, positions, numbers))
    if dataset is None:
        raise ValueError("spglib could not determine the symmetry of the cell")

    found = int(_field(dataset, "number"))
    if space_group is not None and int(space_group) != found:
        warnings.warn(
            f"the given space group {space_group} disagrees with the "
            f"{found} spglib finds for this cell; writing the given one"
        )
        found = int(space_group)

    unique, site = np.unique(_field(dataset, "equivalent_atoms"), return_inverse=True)
    rotation = _emsoft_frame(lattice) @ idealization

    # the given atoms and those of the standard cell are translates of the atoms of
    # one primitive cell
    site_of_primitive = np.empty(len(site), dtype=int)
    site_of_primitive[np.asarray(_field(given, "std_mapping_to_primitive"))] = site
    site_of_atom = site_of_primitive[np.asarray(_field(given, "mapping_to_primitive"))]

    return found, lattice, positions[unique], numbers[unique], rotation, site_of_atom


def _site_debye_waller(atoms: Atoms, site_of_atom: np.ndarray) -> float | list[float]:
    """The Debye-Waller factor ``8 pi^2 U_eq`` [nm²] of each written site, the mean
    over the atoms equivalent to it, or `_DEFAULT_DEBYE_WALLER` for atoms without
    ADP tensors."""
    adp = get_adp(atoms, cartesian=True)
    if adp is None:
        return _DEFAULT_DEBYE_WALLER
    u_eq = np.trace(adp, axis1=1, axis2=2) / 3
    mean = np.bincount(site_of_atom, weights=u_eq) / np.bincount(site_of_atom)
    return (8 * np.pi**2 * mean / 100).tolist()  # Å² -> nm²


def _atom_data(
    scaled: np.ndarray, numbers: np.ndarray, debye_waller
) -> tuple[np.ndarray, np.ndarray]:
    """EMsoft's AtomData/Atomtypes: one column per symmetry-unique site.

    Rows are the fractional coordinates, the occupancy, and the Debye-Waller
    factor in nm².
    """
    n_sites = len(numbers)
    debye_waller = np.broadcast_to(np.asarray(debye_waller, dtype=float), (n_sites,))

    data = np.zeros((5, n_sites), dtype=np.float32)
    data[:3] = scaled.T
    data[3] = 1.0
    data[4] = debye_waller

    return data, np.asarray(numbers, dtype=np.int32)


def _default_npx(pattern: SphericalPattern) -> int:
    """The half-width of the pattern's own square Lambert grid, which an odd
    grid gives exactly; otherwise that of a grid about as fine."""
    northern = pattern.northern
    grid = _lambert_grid(SquareLambertProjection().project(northern.directions))
    # N directions support a grid of about sqrt(N) on a side
    gpts = grid[0] if grid is not None else np.sqrt(len(northern))
    return max(1, int(np.ceil((gpts - 1) / 2)))


def write_emsoft_master_pattern(
    path: str,
    pattern: SphericalPattern,
    atoms: Atoms,
    npx: Optional[int] = None,
    energy: Optional[float] = None,
    space_group: Optional[int] = None,
    sample_tilt: float = 70.0,
    debye_waller: Optional[float | Sequence[float]] = None,
    name: str = "abTEM reciprocity multislice",
    overwrite: bool = False,
) -> None:
    """Write a reference pattern as an EMsoft EBSD master pattern file.

    Parameters
    ----------
    path : str
        Destination ``.h5`` file.
    pattern : SphericalPattern
        The reference pattern, without ensemble axes. The southern hemisphere
        is taken from :attr:`SphericalPattern.southern`.
    atoms : ase.Atoms
        The unit cell the pattern was calculated from, used for the crystal
        metadata a consumer needs to build a phase.
    npx : int, optional
        Half-width of the square Lambert grid; the stored arrays are
        ``2 * npx + 1`` on a side. Defaults to the pattern's own Lambert grid,
        whose values are then written as calculated when it has an odd number
        of points per side, as a reference pattern's has by default.
    energy : float, optional
        Beam energy [eV], recorded as the Monte Carlo ``EkeV``. Defaults to
        ``metadata["energy"]``. The master pattern's energy bin, ``EkeVs``, is
        its backscattered electrons' energy, ``metadata["backscatter_energy"]``
        (their mean, for a pattern averaged over energies), or the beam energy
        if it has none.
    space_group : int, optional
        Space group number. Determined with spglib if not given.
    sample_tilt : float, optional
        Sample tilt [degrees] recorded in the file (default 70.0).
    debye_waller : float or sequence of float, optional
        Debye-Waller factor B of the written sites [nm²], recorded in the file.
        It does not change the pattern. By default ``8 pi^2 U_eq`` of the
        ADP tensors `atoms` carry (see :mod:`abtem.adp`), the mean over the
        equivalent atoms of each site, or 0.005 (0.5 Å²) if they carry none.
        EMsoft holds an isotropic factor only.
    name : str, optional
        Phase name recorded in the file.
    overwrite : bool, optional
        If True, replace an existing file.

    Notes
    -----
    For a pattern of the northern hemisphere alone, the southern one is its
    inversion image, which is only right for a centrosymmetric crystal; build
    the pattern with ``hemisphere='both'`` otherwise.
    """
    try:
        import h5py  # type: ignore[import-untyped]
    except ImportError as error:
        raise ImportError(
            "writing EMsoft master patterns requires h5py; install it with "
            "'pip install h5py', or install abtem[ebsd]"
        ) from error

    if pattern.ensemble_shape != ():
        raise ValueError(
            f"only a single pattern can be written, but this one has ensemble "
            f"shape {pattern.ensemble_shape}"
        )

    if energy is None:
        energy = pattern.metadata.get("energy")
        if energy is None:
            raise ValueError(
                "the pattern carries no beam energy in its metadata; pass energy=..."
            )
    # the energy bin of the master pattern is that of the backscattered electrons
    backscatter_energy = float(pattern.metadata.get("backscatter_energy", energy))

    if npx is None:
        npx = _default_npx(pattern)

    space_group, lattice, scaled, numbers, rotation, site_of_atom = _conventional_cell(
        atoms, space_group
    )
    if debye_waller is None:
        debye_waller = _site_debye_waller(atoms, site_of_atom)
    # the pattern's directions are those of `atoms`; laid out in the frame
    # EMsoft builds from the written lattice, unless the two coincide
    if np.allclose(rotation, np.eye(3), atol=1e-12):
        rotation = None

    def nodes(projection: str, hemisphere: str) -> np.ndarray:
        # EMsoft's square Lambert grid is SquareLambertProjection's, transposed:
        # EMsoft swaps the two coordinates when it looks a direction up
        # (CalcEBSDPatternSingleFull) and stores arrays in Fortran order.
        return pattern._interpolate_nodes(
            2 * npx + 1, validate_projection(projection), hemisphere, rotation
        ).T

    northern = nodes("lambert", "north")
    southern = nodes("lambert", "south")

    # The stereographic arrays are only for display, and a Lambert-sampled
    # pattern cannot fill a stereographic grid exactly.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SparseProjectionWarning)
        stereographic_n = nodes("stereographic", "north")
        stereographic_s = nodes("stereographic", "south")

    if np.any(northern < 0.0):
        warnings.warn(
            "the pattern contains negative intensities, which a master pattern "
            "should not; check the calculation before indexing against it"
        )

    energies_kev = np.array([backscatter_energy / 1e3], dtype=np.float32)
    atom_data, atom_types = _atom_data(scaled, numbers, debye_waller)

    conventional = Cell(lattice)
    lengths = conventional.lengths() / 10.0  # Å -> nm, EMsoft's convention
    angles = conventional.angles()

    mode = "w" if overwrite else "w-"
    with h5py.File(path, mode) as f:
        crystal = f.create_group("CrystalData")
        crystal.create_dataset("AtomData", data=atom_data)
        crystal.create_dataset("Atomtypes", data=atom_types)
        crystal.create_dataset(
            "CrystalSystem", data=_scalar(_crystal_system(space_group), np.int32)
        )
        crystal.create_dataset(
            "LatticeParameters",
            data=np.concatenate([lengths, angles]).astype(np.float64),
        )
        crystal.create_dataset("Natomtypes", data=_scalar(len(atom_types), np.int32))
        crystal.create_dataset("SpaceGroupNumber", data=_scalar(space_group, np.int32))
        crystal.create_dataset("SpaceGroupSetting", data=_scalar(1, np.int32))
        crystal.create_dataset("Source", data=_string(name))
        crystal.create_dataset("ProgramName", data=_string("abtem.ebsd"))

        master = f.create_group("EMData/EBSDmaster")
        master.create_dataset(
            "BetheParameters", data=np.array([4.0, 8.0, 50.0, 1.0], dtype=np.float32)
        )
        master.create_dataset("EkeVs", data=energies_kev)
        # (numset, numEbins, ny, nx)
        master.create_dataset("mLPNH", data=northern[None, None].astype(np.float32))
        master.create_dataset("mLPSH", data=southern[None, None].astype(np.float32))
        # (numEbins, ny, nx)
        master.create_dataset(
            "masterSPNH", data=stereographic_n[None].astype(np.float32)
        )
        master.create_dataset(
            "masterSPSH", data=stereographic_s[None].astype(np.float32)
        )
        master.create_dataset("numEbins", data=_scalar(1, np.int32))
        master.create_dataset("numset", data=_scalar(1, np.int32))
        master.create_dataset("lastEnergy", data=_scalar(1, np.int32))
        master.create_dataset("xtalname", data=_string(f"{name}.xtal"))

        nml = f.create_group("NMLparameters")
        master_nml = nml.create_group("EBSDMasterNameList")
        master_nml.create_dataset("dmin", data=_scalar(0.05, np.float32))
        master_nml.create_dataset("latgridtype", data=_string("Lambert"))
        master_nml.create_dataset("npx", data=_scalar(npx, np.int32))
        master_nml.create_dataset("combinesites", data=_scalar(0, np.int32))
        master_nml.create_dataset("uniform", data=_scalar(0, np.int32))
        master_nml.create_dataset("energyfile", data=_string(path))

        mc_nml = nml.create_group("MCCLNameList")
        mc_nml.create_dataset("Ebinsize", data=_scalar(1.0, np.float64))
        mc_nml.create_dataset(
            "Ehistmin", data=_scalar(float(energies_kev[0]), np.float64)
        )
        mc_nml.create_dataset("EkeV", data=_scalar(energy / 1e3, np.float64))
        mc_nml.create_dataset("MCmode", data=_string("CSDA"))
        mc_nml.create_dataset("dataname", data=_string(path))
        mc_nml.create_dataset("depthmax", data=_scalar(100.0, np.float64))
        mc_nml.create_dataset("depthstep", data=_scalar(1.0, np.float64))
        mc_nml.create_dataset("numsx", data=_scalar(2 * npx + 1, np.int32))
        mc_nml.create_dataset("sig", data=_scalar(float(sample_tilt), np.float64))
        mc_nml.create_dataset("omega", data=_scalar(0.0, np.float64))
        mc_nml.create_dataset("totnum_el", data=_scalar(0, np.int32))
        mc_nml.create_dataset("multiplier", data=_scalar(1, np.int32))
        mc_nml.create_dataset("xtalname", data=_string(f"{name}.xtal"))

        bethe = nml.create_group("BetheList")
        for key, value in [("c1", 4.0), ("c2", 8.0), ("c3", 50.0), ("sgdbdiff", 1.0)]:
            bethe.create_dataset(key, data=_scalar(value, np.float32))

        header = f.create_group("EMheader/EBSDmaster")
        header.create_dataset("ProgramName", data=_string("EMEBSDmaster.f90"))
        header.create_dataset("Version", data=_string("abTEM"))
