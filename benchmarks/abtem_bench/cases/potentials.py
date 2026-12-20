"""Potential building."""

import numpy as np

from abtem_bench.fixtures import silicon, srtio3
from abtem_bench.registry import Tier, Tolerance, Variant, case


def has_chunked_slices(abtem):
    """Whether the ref's potentials have ``generate_chunked_slices``, which sizes
    the chunks of a potential from the memory budget (``"auto"``)."""
    return hasattr(abtem.Potential, "generate_chunked_slices")


@case(
    "potential.infinite",
    tags={"potential", "v1.1"},
    tiers={
        "quick": Tier(
            gpts=(256, 256),
            reps=(4, 4, 8),
            slice_thickness=2.0,
            chunk=4,
            structure="si",
            timeout=120,
        ),
        "standard": Tier(
            gpts=(1024, 1024),
            reps=(8, 8, 15),
            slice_thickness=2.0,
            chunk=8,
            structure="srtio3",
            timeout=600,
        ),
        "large": Tier(
            gpts=(4096, 4096),
            reps=(20, 20, 75),
            slice_thickness=2.0,
            chunk=8,
            structure="si",
            devices=("gpu",),
        ),
    },
    variants={
        "auto": Variant(chunk=None, flag=False, requires=has_chunked_slices),
    },
    outputs=("projected", "slice_sums"),
    tolerance=Tolerance(),
    warmup="cold_only",
)
def potential_infinite(p, device):
    """Build the potential (infinite projection, lobato) in chunks of slices.

    A one-shot workload: the cold cost is what a user pays, so there is no
    warm-up and no repeat. The potential is built ``chunk`` slices at a time,
    as multislice builds it (``potential.slice-chunk-size``; the ``auto``
    variant leaves the size to abTEM, which on a GPU sizes it from the free
    memory and on a CPU makes one chunk), so the memory held is one chunk at
    every tier: the whole potential of the large tier (301 slices of
    4096 x 4096 in float64 since #710, 40 GB; 204 slices, 27 GB, before) is
    more than many GPUs hold. Two outputs keep most of what the whole
    potential shows: ``projected``, the sum over z, sees a change within the
    plane of a slice, and ``slice_sums``, the sum of each slice, sees a change
    along z (slice boundaries, atoms in another slice, a shifted stack). Slices
    of equal sum swapped with each other (in Si, any two within a period) are
    seen by neither. A ref without
    ``generate_chunked_slices`` (v1.0.10 to v1.0.12) builds the same chunks with
    ``Potential.build(first_slice, last_slice)`` and has no ``auto`` variant.

    shortcut: the chunks are reduced by hand because a lazy ``build()`` puts
    every slice in one dask chunk; once it chunks along z, use it instead.
    """
    from abtem import Potential

    atoms = silicon(p.reps) if p.structure == "si" else srtio3(p.reps)
    potential = Potential(
        atoms,
        gpts=p.gpts,
        slice_thickness=p.slice_thickness,
        parametrization="lobato",
        projection="infinite",
        device=device,
    )

    def run():
        if hasattr(potential, "generate_chunked_slices"):
            chunks = potential.generate_chunked_slices()
        else:
            n = potential.num_slices
            chunks = (
                potential.build(first, min(first + p.chunk, n), lazy=False)
                for first in range(0, n, p.chunk)
            )
        projected, slice_sums = None, []
        for chunk in chunks:
            image = chunk.project()
            if projected is None:
                projected = image
            else:
                projected.array[...] += image.array
            sums = chunk.array.sum(axis=(-2, -1))
            slice_sums.append(sums.get() if hasattr(sums, "get") else sums)
        return {"projected": projected, "slice_sums": np.concatenate(slice_sums)}

    return run
