"""Logic tests for abTEM's multi-GPU support that need no real multi-GPU hardware.

Covers the client-suitability check, the memoized cluster lifecycle, and the
GPU execution-context resolution shared by ``_compute`` and the ``to_zarr``
save path -- via mocks / a threaded CPU cluster -- so the behaviour is
exercised on ordinary (single-GPU or CPU) CI.
"""

import asyncio
import sys
import types
import warnings
from unittest import mock

import pytest

from utils import (
    INSUFFICIENT_DRIVER_ERROR,
    NO_DEVICE_ERROR,
    CUDARuntimeErrorStandIn,
    cupy_cuda_stand_in,
    requires_gpu,
)

import abtem
import abtem.array
from abtem.core import backend
from abtem.core.backend import cp, is_gpu_dask_client


# --------------------------------------------------------------------------
# is_gpu_dask_client  (needs only distributed; no cupy / GPU)
# --------------------------------------------------------------------------


def test_is_gpu_dask_client_none():
    assert is_gpu_dask_client(None) is False


def test_is_gpu_dask_client_closed():
    assert is_gpu_dask_client(mock.Mock(status="closed")) is False


def test_is_gpu_dask_client_single_threaded_running():
    client = mock.Mock(status="running", asynchronous=False)
    client.nthreads.return_value = {"w1": 1, "w2": 1}
    assert is_gpu_dask_client(client) is True


def test_is_gpu_dask_client_rejects_multithreaded():
    client = mock.Mock(status="running", asynchronous=False)
    client.nthreads.return_value = {"w1": 2}
    assert is_gpu_dask_client(client) is False


def test_is_gpu_dask_client_raises_what_the_scheduler_query_raises():
    client = mock.Mock(status="running", asynchronous=False)
    client.nthreads.side_effect = OSError("connection to the scheduler dropped")
    with pytest.raises(OSError, match="dropped"):
        is_gpu_dask_client(client)


def test_is_gpu_dask_client_rejects_empty():
    client = mock.Mock(status="running", asynchronous=False)
    client.nthreads.return_value = {}
    assert is_gpu_dask_client(client) is False


@pytest.mark.filterwarnings("ignore")
def test_is_gpu_dask_client_rejects_an_asynchronous_client_in_its_event_loop():
    """Inside its event loop an asynchronous client answers with coroutines, so a
    single-threaded one is still not used for a synchronous compute."""
    from distributed import Client, LocalCluster

    async def check():
        async with LocalCluster(
            asynchronous=True,
            processes=False,
            n_workers=1,
            threads_per_worker=1,
            dashboard_address=":0",
        ) as cluster:
            async with Client(cluster, asynchronous=True) as client:
                return is_gpu_dask_client(client)

    assert asyncio.run(check()) is False


@pytest.mark.filterwarnings("ignore")
def test_is_gpu_dask_client_rejects_real_cpu_cluster():
    """A plain threaded LocalCluster (opened for the dashboard) is unsafe for CuPy."""
    from distributed import Client, LocalCluster

    with LocalCluster(
        processes=False, n_workers=1, threads_per_worker=2, dashboard_address=":0"
    ) as cluster:
        with Client(cluster) as client:
            assert is_gpu_dask_client(client) is False


# --------------------------------------------------------------------------
# ensure_cuda_cluster  (mocked dask_cuda; no GPU)
# --------------------------------------------------------------------------


@pytest.fixture
def no_gpu(monkeypatch):
    """No CuPy, so the cluster tests do not probe the machine's own driver."""
    monkeypatch.setattr(backend, "cp", None)


def _fake_dask_cuda_module():
    m = types.ModuleType("dask_cuda")
    # ensure_cuda_cluster may pass memory_limit=..., so accept **kwargs
    m.LocalCUDACluster = type("LocalCUDACluster", (), {"__init__": lambda self, **kw: None})
    return m


def test_ensure_cuda_cluster_memoizes(monkeypatch, no_gpu):
    monkeypatch.setattr(backend, "_cuda_cluster_client", None)
    monkeypatch.setitem(sys.modules, "dask_cuda", _fake_dask_cuda_module())
    created = []

    def fake_client(cluster):
        created.append(1)
        return mock.Mock(status="running")

    monkeypatch.setattr("distributed.Client", fake_client)

    c1 = backend.ensure_cuda_cluster()
    c2 = backend.ensure_cuda_cluster()
    assert c1 is c2
    assert len(created) == 1  # created once, then reused


def test_ensure_cuda_cluster_recreates_when_dead(monkeypatch, no_gpu):
    monkeypatch.setattr(backend, "_cuda_cluster_client", mock.Mock(status="closed"))
    monkeypatch.setitem(sys.modules, "dask_cuda", _fake_dask_cuda_module())
    created = []

    def fake_client(cluster):
        created.append(1)
        return mock.Mock(status="running")

    monkeypatch.setattr("distributed.Client", fake_client)

    client = backend.ensure_cuda_cluster()
    assert client.status == "running"
    assert len(created) == 1  # stale/closed client discarded and rebuilt


def test_ensure_cuda_cluster_requires_dask_cuda(monkeypatch):
    monkeypatch.setattr(backend, "_cuda_cluster_client", None)
    monkeypatch.setitem(sys.modules, "dask_cuda", None)  # force ImportError on import
    with pytest.raises(RuntimeError, match="dask-cuda"):
        backend.ensure_cuda_cluster()


def _fake_dask_cuda_capturing(captured):
    m = types.ModuleType("dask_cuda")

    def init(self, **kwargs):
        captured.update(kwargs)

    m.LocalCUDACluster = type("LocalCUDACluster", (), {"__init__": init})
    return m


def test_ensure_cuda_cluster_forwards_rmm_pool_and_devices(monkeypatch, no_gpu):
    monkeypatch.setattr(backend, "_cuda_cluster_client", None)
    captured = {}
    monkeypatch.setitem(sys.modules, "dask_cuda", _fake_dask_cuda_capturing(captured))
    monkeypatch.setattr(
        "distributed.Client", lambda cluster: mock.Mock(status="running")
    )
    with abtem.config.set(
        {"dask.multi-gpu-rmm-pool": "20 GB", "dask.multi-gpu-devices": [0, 2]}
    ):
        backend.ensure_cuda_cluster()
    assert captured.get("rmm_pool_size") == "20 GB"
    assert captured.get("CUDA_VISIBLE_DEVICES") == "0,2"


@pytest.mark.parametrize(
    "devices, expected", [(1, "1"), (0, "0"), ("", None), ([], None)], ids=repr
)
def test_ensure_cuda_cluster_takes_a_single_device_index(
    monkeypatch, no_gpu, devices, expected
):
    """``ABTEM_DASK__MULTI_GPU_DEVICES=1`` delivers the integer 1, and ``=0`` the
    integer 0; an empty value still spans every GPU."""
    monkeypatch.setattr(backend, "_cuda_cluster_client", None)
    captured = {}
    monkeypatch.setitem(sys.modules, "dask_cuda", _fake_dask_cuda_capturing(captured))
    monkeypatch.setattr(
        "distributed.Client", lambda cluster: mock.Mock(status="running")
    )
    with abtem.config.set({"dask.multi-gpu-devices": devices}):
        backend.ensure_cuda_cluster()
    assert captured.get("CUDA_VISIBLE_DEVICES") == expected


def test_ensure_cuda_cluster_defaults_omit_optional_kwargs(monkeypatch, no_gpu):
    monkeypatch.setattr(backend, "_cuda_cluster_client", None)
    captured = {}
    monkeypatch.setitem(sys.modules, "dask_cuda", _fake_dask_cuda_capturing(captured))
    monkeypatch.setattr(
        "distributed.Client", lambda cluster: mock.Mock(status="running")
    )
    backend.ensure_cuda_cluster()
    assert "rmm_pool_size" not in captured
    assert "CUDA_VISIBLE_DEVICES" not in captured


def _fake_cupy(get_device_count):
    """A stand-in for ``backend.cp`` exposing the device probe of
    ``ensure_cuda_cluster``."""
    return types.SimpleNamespace(cuda=cupy_cuda_stand_in(get_device_count))


def _start_cuda_cluster(monkeypatch, cupy_stand_in):
    """Start the cluster against ``cupy_stand_in`` and return the keyword
    arguments that reached ``LocalCUDACluster``."""
    monkeypatch.setattr(backend, "_cuda_cluster_client", None)
    monkeypatch.setattr(backend, "cp", cupy_stand_in)
    captured = {}
    monkeypatch.setitem(sys.modules, "dask_cuda", _fake_dask_cuda_capturing(captured))
    monkeypatch.setattr(
        "distributed.Client", lambda cluster: mock.Mock(status="running")
    )
    backend.ensure_cuda_cluster()
    return captured


def test_ensure_cuda_cluster_raises_a_failing_device_count_every_time(monkeypatch):
    """CuPy's ``is_available()`` would answer False from the second call on."""

    def failing_count():
        raise CUDARuntimeErrorStandIn(*INSUFFICIENT_DRIVER_ERROR)

    cupy_stand_in = _fake_cupy(failing_count)
    for _ in range(2):
        with pytest.raises(CUDARuntimeErrorStandIn, match="InsufficientDriver"):
            _start_cuda_cluster(monkeypatch, cupy_stand_in)


@pytest.mark.parametrize("n_gpus", [2, 3])
def test_ensure_cuda_cluster_gives_each_worker_a_share_of_the_memory(
    monkeypatch, n_gpus
):
    from distributed.system import MEMORY_LIMIT

    captured = _start_cuda_cluster(monkeypatch, _fake_cupy(lambda: n_gpus))
    assert captured["memory_limit"] == int(0.85 * MEMORY_LIMIT / n_gpus)


@pytest.mark.parametrize(
    "devices, n_workers",
    [([0, 1], 2), ("0,2,3", 3), ((1,), 1), (1, 1), (0, 1)],
    ids=str,
)
def test_ensure_cuda_cluster_divides_the_memory_among_the_listed_devices(
    monkeypatch, devices, n_workers
):
    from distributed.system import MEMORY_LIMIT

    with abtem.config.set({"dask.multi-gpu-devices": devices}):
        captured = _start_cuda_cluster(monkeypatch, _fake_cupy(lambda: 4))
    assert captured["memory_limit"] == int(0.85 * MEMORY_LIMIT / n_workers)


def _no_device_count():
    raise CUDARuntimeErrorStandIn(*NO_DEVICE_ERROR)


@pytest.mark.parametrize(
    "cupy_stand_in",
    [None, _fake_cupy(_no_device_count)],
    ids=["no cupy", "no device"],
)
def test_ensure_cuda_cluster_without_a_device_leaves_worker_memory_to_dask_cuda(
    monkeypatch, cupy_stand_in
):
    assert "memory_limit" not in _start_cuda_cluster(monkeypatch, cupy_stand_in)


def test_ensure_cuda_cluster_explains_missing_main_guard(monkeypatch, no_gpu):
    """The cryptic multiprocessing spawn error is translated into guidance."""
    monkeypatch.setattr(backend, "_cuda_cluster_client", None)

    def raise_bootstrapping(self, **kwargs):
        raise RuntimeError(
            "An attempt has been made to start a new process before the "
            "current process has finished its bootstrapping phase."
        )

    m = types.ModuleType("dask_cuda")
    m.LocalCUDACluster = type("LocalCUDACluster", (), {"__init__": raise_bootstrapping})
    monkeypatch.setitem(sys.modules, "dask_cuda", m)
    with pytest.raises(RuntimeError, match="__main__"):
        backend.ensure_cuda_cluster()


def test_ensure_cuda_cluster_reraises_other_runtime_errors(monkeypatch, no_gpu):
    monkeypatch.setattr(backend, "_cuda_cluster_client", None)

    def raise_other(self, **kwargs):
        raise RuntimeError("something else entirely")

    m = types.ModuleType("dask_cuda")
    m.LocalCUDACluster = type("LocalCUDACluster", (), {"__init__": raise_other})
    monkeypatch.setitem(sys.modules, "dask_cuda", m)
    with pytest.raises(RuntimeError, match="something else entirely"):
        backend.ensure_cuda_cluster()


# --------------------------------------------------------------------------
# _compute scheduler selection on the GPU path  (needs cupy to build gpu meta)
# --------------------------------------------------------------------------


def _no_client(*args, **kwargs):
    raise ValueError("no global client")


def _build_lazy_probe():
    return abtem.Probe(energy=100e3, semiangle_cutoff=20, gpts=32, extent=5).build(lazy=True)


@requires_gpu
@pytest.mark.filterwarnings("ignore")
def test_gpu_no_client_forces_synchronous(monkeypatch):
    import distributed

    monkeypatch.setattr(distributed, "get_client", _no_client)
    captured = {}

    def fake_compute(*args, **kwargs):
        captured.update(kwargs)
        return ([None],)

    monkeypatch.setattr(abtem.array.dask, "compute", fake_compute)
    with abtem.config.set({"device": "gpu", "dask.multi-gpu": False}):
        _build_lazy_probe().compute(progress_bar=False)
    assert captured.get("scheduler") == "synchronous"
    # the removed dead kwargs must not reappear
    assert "num_workers" not in captured and "threads_per_worker" not in captured


@pytest.mark.parametrize("device", ["GPU", "cupy"])
def test_another_spelling_of_the_gpu_device_selects_the_gpu_scheduler(
    monkeypatch, device
):
    import distributed

    monkeypatch.setattr(distributed, "get_client", _no_client)
    _patch_no_cupy_check(monkeypatch)
    captured = {}

    def fake_compute(*args, **kwargs):
        captured.update(kwargs)
        return ([None],)

    monkeypatch.setattr(abtem.array.dask, "compute", fake_compute)
    probe = _build_lazy_probe()
    with abtem.config.set({"device": device, "dask.multi-gpu": False}):
        probe.compute(progress_bar=False)
    assert captured.get("scheduler") == "synchronous"


@requires_gpu
@pytest.mark.filterwarnings("ignore")
def test_multigpu_config_starts_cluster(monkeypatch):
    import distributed

    monkeypatch.setattr(distributed, "get_client", _no_client)
    started = []
    monkeypatch.setattr(
        abtem.array, "ensure_cuda_cluster",
        lambda: (started.append(1), mock.Mock(status="running"))[1],
    )
    monkeypatch.setattr(abtem.array, "is_gpu_dask_client", lambda c: c is not None)
    monkeypatch.setattr(abtem.array.cp.cuda.runtime, "getDeviceCount", lambda: 2)
    monkeypatch.setattr(abtem.array.dask, "compute", lambda *a, **k: ([None],))

    with abtem.config.set({"device": "gpu", "dask.multi-gpu": True}):
        _build_lazy_probe().compute(progress_bar=False)
    assert started == [1]


@requires_gpu
@pytest.mark.filterwarnings("ignore")
def test_single_gpu_multigpu_config_no_cluster(monkeypatch):
    import distributed

    monkeypatch.setattr(distributed, "get_client", _no_client)
    started = []
    monkeypatch.setattr(abtem.array, "ensure_cuda_cluster", lambda: started.append(1))
    monkeypatch.setattr(abtem.array.cp.cuda.runtime, "getDeviceCount", lambda: 1)
    captured = {}

    def fake_compute(*args, **kwargs):
        captured.update(kwargs)
        return ([None],)

    monkeypatch.setattr(abtem.array.dask, "compute", fake_compute)
    with abtem.config.set({"device": "gpu", "dask.multi-gpu": True}):
        _build_lazy_probe().compute(progress_bar=False)
    assert started == []  # only one GPU -> no cluster
    assert captured.get("scheduler") == "synchronous"


@requires_gpu
@pytest.mark.filterwarnings("ignore")
def test_explicit_scheduler_skips_cluster(monkeypatch):
    import distributed

    monkeypatch.setattr(distributed, "get_client", _no_client)
    started = []
    monkeypatch.setattr(abtem.array, "ensure_cuda_cluster", lambda: started.append(1))
    monkeypatch.setattr(abtem.array.cp.cuda.runtime, "getDeviceCount", lambda: 2)
    captured = {}

    def fake_compute(*args, **kwargs):
        captured.update(kwargs)
        return ([None],)

    monkeypatch.setattr(abtem.array.dask, "compute", fake_compute)
    with abtem.config.set({"device": "gpu", "dask.multi-gpu": True}):
        _build_lazy_probe().compute(progress_bar=False, scheduler="synchronous")
    assert started == []  # user asked for a scheduler -> no cluster spun up
    assert captured.get("scheduler") == "synchronous"


# --------------------------------------------------------------------------
# _resolve_gpu_scheduler  (shared by ArrayObject.compute and the save paths)
# --------------------------------------------------------------------------


def _patch_no_cupy_check(monkeypatch):
    monkeypatch.setattr(abtem.array, "check_cupy_is_installed", lambda: None)


def test_resolve_gpu_scheduler_no_client_forces_synchronous(monkeypatch):
    import distributed

    _patch_no_cupy_check(monkeypatch)
    monkeypatch.setattr(distributed, "get_client", _no_client)
    with abtem.config.set({"dask.multi-gpu": False}):
        kwargs = abtem.array._resolve_gpu_scheduler({})
    assert kwargs.get("scheduler") == "synchronous"


def test_resolve_gpu_scheduler_cuda_client_left_in_charge(monkeypatch):
    import distributed

    _patch_no_cupy_check(monkeypatch)
    monkeypatch.setattr(
        distributed, "get_client", lambda *a, **k: mock.Mock(status="running")
    )
    monkeypatch.setattr(abtem.array, "is_gpu_dask_client", lambda c: True)
    kwargs = abtem.array._resolve_gpu_scheduler({})
    assert "scheduler" not in kwargs


def test_resolve_gpu_scheduler_explicit_scheduler_untouched(monkeypatch):
    import distributed

    _patch_no_cupy_check(monkeypatch)
    monkeypatch.setattr(distributed, "get_client", _no_client)
    started = []
    monkeypatch.setattr(abtem.array, "ensure_cuda_cluster", lambda: started.append(1))
    with abtem.config.set({"dask.multi-gpu": True}):
        kwargs = abtem.array._resolve_gpu_scheduler({"scheduler": "synchronous"})
    assert started == []  # user asked for a scheduler -> no cluster spun up
    assert kwargs["scheduler"] == "synchronous"


@pytest.mark.parametrize(
    "value, warns", [("false", False), ("False", False), ("off", True)]
)
def test_resolve_gpu_scheduler_a_quoted_false_starts_no_cluster(
    monkeypatch, value, warns
):
    # The string "false" of a quoted YAML value is off; any other string is no
    # switch and gives the default, off, with a warning naming the key.
    import distributed

    _patch_no_cupy_check(monkeypatch)
    monkeypatch.setattr(distributed, "get_client", _no_client)
    started = []
    monkeypatch.setattr(abtem.array, "ensure_cuda_cluster", lambda: started.append(1))
    with abtem.config.set({"dask.multi-gpu": value}):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            kwargs = abtem.array._resolve_gpu_scheduler({})
    named = [w for w in caught if "configuration 'dask.multi-gpu'" in str(w.message)]
    assert len(named) == warns
    assert started == []
    assert kwargs.get("scheduler") == "synchronous"


def test_resolve_gpu_scheduler_starts_cluster(monkeypatch):
    import distributed

    _patch_no_cupy_check(monkeypatch)
    monkeypatch.setattr(distributed, "get_client", _no_client)
    fake_client = mock.Mock(status="running")
    started = []
    monkeypatch.setattr(
        abtem.array,
        "ensure_cuda_cluster",
        lambda: (started.append(1), fake_client)[1],
    )
    monkeypatch.setattr(abtem.array, "is_gpu_dask_client", lambda c: c is fake_client)
    fake_cp = mock.Mock()
    fake_cp.cuda.runtime.getDeviceCount.return_value = 2
    monkeypatch.setattr(abtem.array, "cp", fake_cp)
    with abtem.config.set({"dask.multi-gpu": True}):
        kwargs = abtem.array._resolve_gpu_scheduler({})
    assert started == [1]
    assert "scheduler" not in kwargs  # the cluster client is left in charge


def test_resolve_gpu_scheduler_warns_when_single_gpu(monkeypatch):
    import distributed

    _patch_no_cupy_check(monkeypatch)
    monkeypatch.setattr(distributed, "get_client", _no_client)
    started = []
    monkeypatch.setattr(abtem.array, "ensure_cuda_cluster", lambda: started.append(1))
    fake_cp = mock.Mock()
    fake_cp.cuda.runtime.getDeviceCount.return_value = 1
    monkeypatch.setattr(abtem.array, "cp", fake_cp)
    with abtem.config.set({"dask.multi-gpu": True}):
        with pytest.warns(UserWarning, match="only one GPU"):
            kwargs = abtem.array._resolve_gpu_scheduler({})
    assert started == []  # declined; and no longer silently
    assert kwargs["scheduler"] == "synchronous"


def test_resolve_gpu_scheduler_warns_on_unsuitable_client(monkeypatch):
    import distributed

    _patch_no_cupy_check(monkeypatch)
    monkeypatch.setattr(
        distributed, "get_client", lambda *a, **k: mock.Mock(status="running")
    )
    monkeypatch.setattr(abtem.array, "is_gpu_dask_client", lambda c: False)
    with abtem.config.set({"dask.multi-gpu": True}):
        with pytest.warns(UserWarning, match="not a single-threaded"):
            kwargs = abtem.array._resolve_gpu_scheduler({})
    assert kwargs["scheduler"] == "synchronous"


# --------------------------------------------------------------------------
# get_cuda_cluster_client  (public, side-effect-free accessor)
# --------------------------------------------------------------------------


def test_get_cuda_cluster_client_returns_running(monkeypatch):
    running = mock.Mock(status="running")
    monkeypatch.setattr(backend, "_cuda_cluster_client", running)
    assert backend.get_cuda_cluster_client() is running


def test_get_cuda_cluster_client_none_when_absent_or_dead(monkeypatch):
    monkeypatch.setattr(backend, "_cuda_cluster_client", None)
    assert backend.get_cuda_cluster_client() is None
    monkeypatch.setattr(backend, "_cuda_cluster_client", mock.Mock(status="closed"))
    assert backend.get_cuda_cluster_client() is None


# --------------------------------------------------------------------------
# to_zarr resolves the GPU execution context (the save path must distribute
# like .compute() does; previously it silently forced single-GPU synchronous
# and never consulted dask.multi-gpu)
# --------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore")
def test_to_zarr_starts_cluster_when_multigpu(monkeypatch, tmp_path):
    import distributed

    _patch_no_cupy_check(monkeypatch)
    monkeypatch.setattr(distributed, "get_client", _no_client)
    started = []
    monkeypatch.setattr(
        abtem.array,
        "ensure_cuda_cluster",
        lambda: (started.append(1), mock.Mock(status="running"))[1],
    )
    # Report the (mock) cluster unsuitable so the write still runs on the
    # local synchronous scheduler with the actually-CPU-backed test arrays.
    monkeypatch.setattr(abtem.array, "is_gpu_dask_client", lambda c: False)
    fake_cp = mock.Mock()
    fake_cp.cuda.runtime.getDeviceCount.return_value = 2
    monkeypatch.setattr(abtem.array, "cp", fake_cp)

    waves = _build_lazy_probe()
    with abtem.config.set({"device": "gpu", "dask.multi-gpu": True}):
        waves.to_zarr(str(tmp_path / "waves.zarr"), progress_bar=False)
    assert started == [1]
    assert (tmp_path / "waves.zarr").exists()


def test_to_zarr_roundtrip_cpu(tmp_path):
    waves = _build_lazy_probe()
    url = str(tmp_path / "waves.zarr")
    waves.to_zarr(url, progress_bar=False)
    loaded = abtem.from_zarr(url)
    import numpy as np

    np.testing.assert_allclose(
        loaded.compute().array, waves.compute().array, rtol=1e-6
    )


def test_to_zarr_compute_false_returns_delayed(tmp_path):
    from dask.delayed import Delayed

    waves = _build_lazy_probe()
    delayed = waves.to_zarr(str(tmp_path / "waves.zarr"), compute=False)
    assert isinstance(delayed, Delayed)
    delayed.compute()
    assert (tmp_path / "waves.zarr").exists()


def _worker_precision():
    from abtem.core import config

    return config.get("precision")


def _worker_config_snapshot():
    import copy

    from abtem.core.config import config as config_dict

    return copy.deepcopy(config_dict)


@pytest.fixture(scope="module")
def _shared_process_cluster():
    # Each worker process cold-imports abtem (seconds each), so the two
    # config-push tests share one cluster per xdist worker. The client is not
    # made the default, so the other tests in this module keep dask's local
    # schedulers; tests enter it with ``client.as_current()``.
    distributed = pytest.importorskip("distributed")
    with distributed.LocalCluster(
        n_workers=2, processes=True, threads_per_worker=1, dashboard_address=":0"
    ) as cluster, distributed.Client(cluster, set_as_default=False) as client:
        yield client


@pytest.fixture
def process_client(_shared_process_cluster):
    """The shared process-cluster client, with its workers on the default config
    and the push token cleared, however the previous test left them."""
    client = _shared_process_cluster
    backend._pushed_config_token = None
    backend.push_config_to_workers(client)
    backend._pushed_config_token = None
    yield client
    backend._pushed_config_token = None


def test_workers_see_identical_config(process_client):
    from abtem.core import config
    from abtem.core.config import config as client_config_dict

    client = process_client
    with client.as_current():
        assert set(client.run(_worker_precision).values()) == {"float32"}

        with config.set(
            {
                "precision": "float64",
                "cupy.fft-cache-size": "3 GB",
                "potential.slice-chunk-size": 7,
            }
        ):
            backend.push_config_to_workers(client)
            assert set(client.run(_worker_precision).values()) == {"float64"}

            # An unchanged configuration is not pushed again.
            token = backend._pushed_config_token
            backend.push_config_to_workers(client)
            assert backend._pushed_config_token is token

            # Every worker must hold a config identical to the client's merged
            # configuration -- not just the keys we changed.
            for snapshot in client.run(_worker_config_snapshot).values():
                assert snapshot == client_config_dict

            # The snapshot travels as a named worker plugin, so workers that
            # join later (or are restarted by a Nanny) also receive it.
            plugins = client.run(lambda dask_worker: list(dask_worker.plugins))
            assert all("abtem-config" in names for names in plugins.values())

            # A subsequent change must invalidate the push token and
            # propagate on the next dispatch.
            with config.set({"precision": "float32"}):
                backend.push_config_to_workers(client)
                for snapshot in client.run(_worker_config_snapshot).values():
                    assert snapshot == client_config_dict
                    assert snapshot["precision"] == "float32"


def test_forced_synchronous_scheduler_extends_to_nested_computes():
    import dask
    import dask.array as da
    import numpy as np

    from abtem.array import _nested_compute_guard

    seen = []

    def record(x):
        seen.append(dask.config.get("scheduler", None))
        return x

    lazy = da.from_array(np.ones(2), chunks=1).map_blocks(record)
    seen.clear()  # map_blocks meta-inference ran `record` once at build time

    with _nested_compute_guard({"scheduler": "synchronous"}):
        dask.compute(lazy)
    assert set(seen) == {"synchronous"}

    # The motivating gap: the kwargs route alone does not reach the config a
    # nested compute would read.
    seen.clear()
    with _nested_compute_guard({}):
        dask.compute(lazy, scheduler="synchronous")
    assert seen and all(s != "synchronous" for s in seen)


def test_cpu_distributed_compute_pushes_config(process_client):
    import numpy as np

    from abtem.core import config

    client = process_client
    assert set(client.run(_worker_precision).values()) == {"float32"}
    with client.as_current(), config.set({"precision": "float64"}):
        images = abtem.Images(
            np.ones((8, 8), dtype=np.float32), sampling=1.0
        ).ensure_lazy()
        images.compute(progress_bar=False)

        assert set(client.run(_worker_precision).values()) == {"float64"}


def test_config_plugin_does_not_overwrite_the_clients_own_config():
    # In-process workers (LocalCluster(processes=False)) share the client's
    # config dict. A worker that joins later runs the plugin's setup, which must
    # not replay the old snapshot over configuration changed after the push.
    pytest.importorskip("distributed")
    import copy

    from abtem.core import config
    from abtem.core.config import config as config_dict

    snapshot = copy.deepcopy(config_dict)
    snapshot["precision"] = "float64"
    plugin = backend._make_config_plugin(snapshot)

    with config.set({"precision": "float32"}):
        plugin.setup()
        assert config.get("precision") == "float32"

        # A worker in another process still receives the snapshot.
        plugin._origin_pid = -1
        plugin.setup()
        assert config.get("precision") == "float64"


def test_adding_an_in_process_worker_keeps_the_clients_config():
    distributed = pytest.importorskip("distributed")
    from abtem.core import config

    backend._pushed_config_token = None
    try:
        with distributed.LocalCluster(
            n_workers=1, processes=False, threads_per_worker=1, dashboard_address=":0"
        ) as cluster, distributed.Client(cluster, set_as_default=False) as client:
            with config.set({"precision": "float64"}):
                backend.push_config_to_workers(client)
            assert config.get("precision") == "float32"

            cluster.scale(2)
            client.wait_for_workers(2, timeout=60)
            assert config.get("precision") == "float32"
    finally:
        backend._pushed_config_token = None
        config.set({"precision": "float32"})


class _RecordingTifffile:
    """Stands in for tifffile, which abTEM does not install, and records what
    ``imwrite`` is given."""

    def __init__(self):
        self.written = {}

    def imwrite(self, filename, data, **kwargs):
        self.written[filename] = data

    def imread(self, filename):
        return self.written[filename]


@pytest.fixture(params=["recorded", "tifffile"])
def tifffile_module(request, monkeypatch):
    if request.param == "tifffile":
        return pytest.importorskip("tifffile")

    recorder = _RecordingTifffile()
    monkeypatch.setattr(abtem.array, "_optional_module", lambda *a, **k: recorder)
    return recorder


def test_cpu_distributed_to_tiff_uses_the_clients_config(
    process_client, tmp_path, tifffile_module
):
    import numpy as np

    from abtem.core import config

    client = process_client
    assert set(client.run(_worker_precision).values()) == {"float32"}
    path = str(tmp_path / "intensity.tiff")
    with client.as_current(), config.set({"precision": "float64"}):
        intensity = (
            abtem.PlaneWave(energy=100e3, extent=5, gpts=16)
            .build(lazy=True)
            .intensity()
        )
        with pytest.warns(UserWarning, match="computed in memory"):
            intensity.to_tiff(path)

    assert tifffile_module.imread(path).dtype == np.float64


def test_cpu_distributed_to_zarr_compute_false_uses_the_clients_config(
    process_client, tmp_path
):
    import numpy as np

    from abtem.core import config

    client = process_client
    assert set(client.run(_worker_precision).values()) == {"float32"}
    path = str(tmp_path / "waves.zarr")
    with client.as_current(), config.set({"precision": "float64"}):
        waves = abtem.PlaneWave(energy=100e3, extent=5, gpts=16).build(lazy=True)
        delayed = waves.to_zarr(path, compute=False)

        # The workers hold the configuration of the call, not of whenever the
        # delayed object happens to be computed.
        assert set(client.run(_worker_precision).values()) == {"float64"}
        delayed.compute()

    assert abtem.from_zarr(path).array.dtype == np.complex128


def test_an_attribute_error_from_the_config_plugin_reaches_the_caller(monkeypatch):
    # Registering the plugin runs its setup on every worker; an error there
    # comes back from ``push_config_to_workers`` as it was raised.
    distributed = pytest.importorskip("distributed")
    from distributed.diagnostics.plugin import WorkerPlugin

    class FailingPlugin(WorkerPlugin):
        name = backend._CONFIG_PLUGIN_NAME

        def setup(self, worker=None):
            raise AttributeError("setup of the configuration plugin failed")

    plugin = FailingPlugin()
    monkeypatch.setattr(backend, "_make_config_plugin", lambda snapshot: plugin)
    monkeypatch.setattr(backend, "_pushed_config_token", None)
    with (
        distributed.LocalCluster(
            n_workers=1, processes=False, threads_per_worker=1, dashboard_address=":0"
        ) as cluster,
        distributed.Client(cluster, set_as_default=False) as client,
    ):
        with pytest.raises(AttributeError, match="configuration plugin failed"):
            backend.push_config_to_workers(client)
