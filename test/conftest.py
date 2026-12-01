import os
import sys
import warnings
import zlib

import numpy as np
import pytest
from hypothesis import HealthCheck, Phase, settings

from abtem import config
from abtem.core.backend import cp

config.set({"diagnostics.progress_bar": False})

settings.register_profile(
    "dev",
    max_examples=20,
    print_blob=True,
    deadline=None,
    suppress_health_check=(HealthCheck.too_slow, HealthCheck.data_too_large),
    # Not just Phase.generate: without `explicit` every @example is silently skipped.
    phases=[Phase.explicit, Phase.generate],
)
settings.load_profile("dev")


def pytest_configure(config):
    # Ignore specific warnings globally
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
    )

    # Under pytest-xdist the tests on the GPU share one worker (see
    # pytest_collection_modifyitems), which xdist only honours with the
    # loadgroup scheduler. An explicitly chosen scheduler is left alone.
    if config.pluginmanager.hasplugin("xdist") and (
        getattr(config.option, "dist", None) == "load"
    ):
        config.option.dist = "loadgroup"
    # The workers parse the original command line again, so the scheduler chosen
    # above does not reach them; xdist reads the group of a test from the marker
    # only if the worker was told to use loadgroup.
    if hasattr(config, "workerinput"):
        config.option.loadgroup = True


# How many xdist workers may run GPU tests at the same time. 1 (the default) is
# safe on any card; on one with memory to spare, more (ABTEM_TEST_GPU_WORKERS=4)
# shortens a run whose wall time is otherwise that of the GPU tests one after
# another.
_GPU_WORKERS = max(int(os.environ.get("ABTEM_TEST_GPU_WORKERS", "1")), 1)


def _gpu_group(item) -> str:
    """The xdist group of a GPU test: one of _GPU_WORKERS, chosen by its test
    function, so the cases of one function (and their fixtures) stay on one
    worker."""
    if _GPU_WORKERS == 1:
        return "gpu"
    function = item.nodeid.split("[")[0]
    return f"gpu{zlib.crc32(function.encode()) % _GPU_WORKERS}"


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Confine the tests on the GPU to a single pytest-xdist worker.

    ``-n auto`` sizes the pool from the CPU core count, with no idea that the
    "gpu" device parametrization means real device memory. Each worker that
    lands a GPU test brings up its own CUDA context, and enough of them at once
    exhaust the card; the failure is an error deep inside a kernel or cuFFT
    launch (``CUFFT_EXEC_FAILED``), not a clean skip. Routing every such test
    into one ``xdist_group`` runs at most one at a time whatever ``-n`` is,
    while the CPU tests still fan out over all workers.

    ``tryfirst``: xdist's own hook builds the group suffix of the node ids from
    the markers, so the marker must be added before it runs.
    """
    if cp is None or not config.pluginmanager.hasplugin("xdist"):
        return

    for item in items:
        callspec = getattr(item, "callspec", None)
        if callspec is not None and any(
            isinstance(value, str) and value == "gpu"
            for value in callspec.params.values()
        ):
            item.add_marker(pytest.mark.xdist_group(_gpu_group(item)))


# def pytest_addoption(parser):
#     parser.addoption(
#         "--runslow", action="store_true", default=False, help="run slow tests"
#     )


# def pytest_configure(config):
#     config.addinivalue_line("markers", "slow: mark test as slow to run")


# def pytest_collection_modifyitems(config, items):
#     if config.getoption("--runslow"):
#         return

#     skip_slow = pytest.mark.skip(reason="need --runslow option to run")
#     for item in items:
#         if "slow" in item.keywords:
#             item.add_marker(skip_slow)


@pytest.fixture(autouse=True)
def _undo_gpaw_debug_mode():
    """Take back what GPAW's debug mode does to NumPy.

    GPAW before 26 switches its debug mode on when ``pytest`` has been imported
    (also with ``GPAW_DEBUG`` unset), and once ``gpaw`` is imported, which several
    tests do, it replaces ``np.empty`` and ``np.empty_like`` by versions that fill the
    array with NaN, and makes floating-point errors raise. Both reach every test that
    follows in the process: matplotlib builds its grid of axes in an ``np.empty``
    array of objects, so ``plt.subplots(..., sharey=True)`` fails once that array
    holds NaN instead of None. GPAW keeps the original functions in its module.
    """

    def undo():
        gpaw = sys.modules.get("gpaw")
        if gpaw is not None and hasattr(gpaw, "oldempty"):
            np.empty = gpaw.oldempty
            np.empty_like = gpaw.oldempty_like
            np.seterr(over="warn", divide="warn", invalid="warn", under="ignore")

    undo()
    yield
    undo()
