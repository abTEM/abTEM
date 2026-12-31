"""Write reference patterns in EMsoft's EBSD and ECP master pattern formats.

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

from abtem.core.axes import BackscatterEnergyAxis
from abtem.ebsd.measurements import (
    SparseProjectionWarning,
    SphericalPattern,
    _lambert_grid,
)
from abtem.ebsd.orientations import _spglib_errors
from abtem.ebsd.projections import SquareLambertProjection, validate_projection

__all__ = ["write_emsoft_master_pattern", "read_emsoft_master_pattern"]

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
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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

    unique = np.unique(_field(dataset, "equivalent_atoms"))
    rotation = _emsoft_frame(lattice) @ idealization

    return found, lattice, positions[unique], numbers[unique], rotation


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
    debye_waller: float | Sequence[float] = 0.005,
    name: str = "abTEM reciprocity multislice",
    overwrite: bool = False,
) -> None:
    """Write a reference pattern as an EMsoft EBSD or ECP master pattern file.

    An EBSD pattern is written as EMEBSDmaster writes it, and an ECP pattern
    (``metadata["technique"] == "ECP"``) as EMECPmaster does, so that EMsoft's
    EMECP can calculate patterns from it, with the background of its own Monte
    Carlo file.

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
        ``metadata["energy"]``. The energy bins of an EBSD master pattern,
        ``EkeVs``, are its backscattered electrons' energies: those of
        its backscatter-energy axis, evenly spaced, or
        ``metadata["backscatter_energy"]`` (their mean, for a pattern
        averaged over energies), or the beam energy if it has none. An ECP
        master pattern has the beam energy alone.
    space_group : int, optional
        Space group number. Determined with spglib if not given.
    sample_tilt : float, optional
        Sample tilt [degrees] recorded in an EBSD file (default 70.0).
    debye_waller : float or sequence of float, optional
        Debye-Waller factor per atom [nm²] (default 0.005, i.e. 0.5 Å²),
        recorded in the file. It does not change the pattern.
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

    if energy is None:
        energy = pattern.metadata.get("energy")
        if energy is None:
            raise ValueError(
                "the pattern carries no beam energy in its metadata; pass energy=..."
            )

    # the energy bins of the master pattern are those of the backscattered
    # electrons: an EBSD pattern's backscatter-energy axis, in EMsoft's even,
    # rising steps, or its one energy
    axes = pattern.ensemble_axes_metadata
    if pattern.ensemble_shape == ():
        energies = np.array([float(pattern.metadata.get("backscatter_energy", energy))])
    elif (
        pattern.technique == "EBSD"
        and len(axes) == 1
        and isinstance(axes[0], BackscatterEnergyAxis)
    ):
        energies = np.asarray(axes[0].values, dtype=float)
        order = np.argsort(energies)
        pattern, energies = pattern[order], energies[order]
        steps = np.diff(energies)
        if len(steps) and not np.allclose(steps, steps[0], rtol=1e-6):
            raise ValueError(
                f"EMsoft's energy bins are evenly spaced, but these are not: "
                f"{energies.tolist()} eV; index or reduce_ensemble() the pattern"
            )
    else:
        raise ValueError(
            f"only a single pattern, or an EBSD pattern with a backscatter-energy "
            f"axis, can be written, but this one has ensemble axes "
            f"{[a.label for a in axes]}; index or reduce_ensemble() the pattern"
        )

    if npx is None:
        npx = _default_npx(pattern)

    space_group, lattice, scaled, numbers, rotation = _conventional_cell(
        atoms, space_group
    )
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
        ).swapaxes(-1, -2)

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

    energies_kev = (energies / 1e3).astype(np.float32)
    # (numEbins, ny, nx)
    northern, southern, stereographic_n, stereographic_s = (
        array.reshape((-1,) + array.shape[-2:])
        for array in (northern, southern, stereographic_n, stereographic_s)
    )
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

        nml = f.create_group("NMLparameters")
        bethe = nml.create_group("BetheList")
        for key, value in [("c1", 4.0), ("c2", 8.0), ("c3", 50.0), ("sgdbdiff", 1.0)]:
            bethe.create_dataset(key, data=_scalar(value, np.float32))

        if pattern.technique == "ECP":
            # as EMECPmaster writes it, and ECPreadMasterfile reads it
            master = f.create_group("EMData/ECPmaster")
            master.create_dataset("EkeV", data=_scalar(energy / 1e3, np.float64))
            # (numset, ny, nx)
            master.create_dataset("mLPNH", data=northern.astype(np.float32))
            master.create_dataset("mLPSH", data=southern.astype(np.float32))
            master.create_dataset("masterSPNH", data=stereographic_n.astype(np.float32))
            master.create_dataset("masterSPSH", data=stereographic_s.astype(np.float32))
            master.create_dataset("numset", data=_scalar(1, np.int32))
            master.create_dataset("xtalname", data=_string(f"{name}.xtal"))

            master_nml = nml.create_group("ECPMasterNameList")
            master_nml.create_dataset("dmin", data=_scalar(0.05, np.float32))
            master_nml.create_dataset("npx", data=_scalar(npx, np.int32))
            master_nml.create_dataset("combinesites", data=_scalar(0, np.int32))
            master_nml.create_dataset("energyfile", data=_string(path))

            header = f.create_group("EMheader/ECPmaster")
            header.create_dataset("ProgramName", data=_string("EMECPmaster.f90"))
            header.create_dataset("Version", data=_string("abTEM"))
            return

        master = f.create_group("EMData/EBSDmaster")
        master.create_dataset(
            "BetheParameters", data=np.array([4.0, 8.0, 50.0, 1.0], dtype=np.float32)
        )
        master.create_dataset("EkeVs", data=energies_kev)
        # (numset, numEbins, ny, nx)
        master.create_dataset("mLPNH", data=northern[None].astype(np.float32))
        master.create_dataset("mLPSH", data=southern[None].astype(np.float32))
        # (numEbins, ny, nx)
        master.create_dataset("masterSPNH", data=stereographic_n.astype(np.float32))
        master.create_dataset("masterSPSH", data=stereographic_s.astype(np.float32))
        master.create_dataset("numEbins", data=_scalar(len(energies), np.int32))
        master.create_dataset("numset", data=_scalar(1, np.int32))
        master.create_dataset("lastEnergy", data=_scalar(len(energies), np.int32))
        master.create_dataset("xtalname", data=_string(f"{name}.xtal"))

        master_nml = nml.create_group("EBSDMasterNameList")
        master_nml.create_dataset("dmin", data=_scalar(0.05, np.float32))
        master_nml.create_dataset("latgridtype", data=_string("Lambert"))
        master_nml.create_dataset("npx", data=_scalar(npx, np.int32))
        master_nml.create_dataset("combinesites", data=_scalar(0, np.int32))
        master_nml.create_dataset("uniform", data=_scalar(0, np.int32))
        master_nml.create_dataset("energyfile", data=_string(path))

        mc_nml = nml.create_group("MCCLNameList")
        step = float(energies[1] - energies[0]) / 1e3 if len(energies) > 1 else 1.0
        mc_nml.create_dataset("Ebinsize", data=_scalar(step, np.float64))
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

        header = f.create_group("EMheader/EBSDmaster")
        header.create_dataset("ProgramName", data=_string("EMEBSDmaster.f90"))
        header.create_dataset("Version", data=_string("abTEM"))


def _first(dataset) -> float:
    """A scalar EMsoft writes as a one-element array."""
    return float(np.asarray(dataset).ravel()[0])


def read_emsoft_master_pattern(path: str) -> SphericalPattern:
    """Read an EMsoft EBSD or ECP master pattern file.

    The square Lambert arrays of both hemispheres, summed over the atomic
    sites, become a pattern on their nodes. An EBSD file with several energy
    bins gives a leading :class:`~abtem.core.axes.BackscatterEnergyAxis`. A
    file written by :func:`write_emsoft_master_pattern` reads back as written,
    in the frame of the lattice it records.

    Parameters
    ----------
    path : str
        The ``.h5`` file.

    Returns
    -------
    pattern : SphericalPattern
        With ``metadata["technique"]`` 'EBSD' or 'ECP', and the beam energy.
    """
    try:
        import h5py  # type: ignore[import-untyped]
    except ImportError as error:
        raise ImportError(
            "reading EMsoft master patterns requires h5py; install it with "
            "'pip install h5py', or install abtem[ebsd]"
        ) from error

    with h5py.File(path, "r") as f:
        if "EMData/ECPmaster" in f:
            technique = "ECP"
            master = f["EMData/ECPmaster"]
            # (numset, ny, nx)
            northern = np.asarray(master["mLPNH"], dtype=float).sum(axis=0)
            southern = np.asarray(master["mLPSH"], dtype=float).sum(axis=0)
            energy = _first(master["EkeV"]) * 1e3
            energies = None
        elif "EMData/EBSDmaster" in f:
            technique = "EBSD"
            master = f["EMData/EBSDmaster"]
            # (numset, numEbins, ny, nx)
            northern = np.asarray(master["mLPNH"], dtype=float).sum(axis=0)
            southern = np.asarray(master["mLPSH"], dtype=float).sum(axis=0)
            energies = np.atleast_1d(np.asarray(master["EkeVs"], dtype=float)) * 1e3
            mc = "NMLparameters/MCCLNameList/EkeV"
            energy = _first(f[mc]) * 1e3 if mc in f else energies.max()
        else:
            raise ValueError(f"{path} holds neither an EBSD nor an ECP master pattern")

    # the nodes of the stored grid, as write_emsoft_master_pattern lays them out
    gpts = northern.shape[-1]
    nodes = np.linspace(-1.0, 1.0, gpts)
    x, y = np.meshgrid(nodes, nodes, indexing="ij")
    directions = SquareLambertProjection().unproject(
        np.stack([x.ravel(), y.ravel()], axis=1)
    )

    def values(stored):
        # stored as (y, x); the nodes are (x, y)
        return stored.swapaxes(-1, -2).reshape(stored.shape[:-2] + (gpts * gpts,))

    array = np.concatenate([values(northern), values(southern)], axis=-1)
    # -0.0 on the equator, so that it counts as southern
    directions = np.concatenate([directions, directions * np.array([1.0, 1.0, -1.0])])

    metadata: dict = {
        "energy": energy,
        "technique": technique,
        "label": "backscattered intensity",
        "hemisphere": "both",
        "projection": "lambert",
    }
    axes: list = []
    if energies is not None and len(energies) > 1:
        axes = [BackscatterEnergyAxis(values=tuple(float(e) for e in energies))]
    elif energies is not None:
        array = array[0]
        metadata["backscatter_energy"] = float(energies[0])

    return SphericalPattern(
        array, directions, ensemble_axes_metadata=axes, metadata=metadata
    )
