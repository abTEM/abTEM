import ast
import os
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import abtem
from abtem.core import backend
from utils import requires_mps


# Functions in the Metal backend that touch torch without taking _TORCH_LOCK,
# each for a reason that keeps it safe: it launches no Metal work, or it is
# only ever called from inside a function that already holds the lock.
_UNLOCKED_BY_DESIGN = {
    "is_available": "queries the backend, launches nothing",
    "_check_available": "queries the backend, launches nothing",
    "_wrap": "an isinstance check",
    "iscomplexobj": "a dtype query",
    "_unwrap_key": "only called under the lock, from __getitem__/__setitem__",
    "_resolve_reversed_slices": "only called under the lock, from __getitem__",
    "_common_dtype": "only called under the lock, from the contractions",
}


def test_metal_backend_serializes_every_torch_call():
    """PyTorch's MPS backend is not thread-safe, and dask's threaded scheduler
    reaches it from several threads at once, so every function that launches
    Metal work has to hold _TORCH_LOCK. A missing @_serialized is invisible
    to any single-threaded test, and in a threaded run shows up only as an
    intermittent abort or hang -- so check the source for it instead.

    Needs neither torch nor Apple silicon: it only parses the module.
    """
    source_path = Path(__file__).parents[1] / "abtem" / "core" / "_torch.py"
    source = source_path.read_text()
    tree = ast.parse(source)

    def is_serialized(function):
        return any(
            isinstance(decorator, ast.Name) and decorator.id == "_serialized"
            for decorator in function.decorator_list
        )

    def calls_torch(function):
        return any(
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "torch"
            for node in ast.walk(function)
        )

    def returns_serialized_closure(function):
        # the factories (_elementwise, _fft_func, ...) wrap what they build
        return "return _serialized(" in ast.get_source_segment(source, function)

    unlocked = sorted(
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and calls_torch(node)
        and not is_serialized(node)
        and not returns_serialized_closure(node)
        and node.name not in _UNLOCKED_BY_DESIGN
    )

    assert not unlocked, (
        f"these functions reach torch without @_serialized: {unlocked}. "
        "Decorate them, or add them to _UNLOCKED_BY_DESIGN with the reason "
        "they are safe."
    )


# Importing PyTorch can break CuPy's kernel compilation in the same process
# (observed with a ROCm build), so on a machine that cannot have a Metal device
# neither asking for 'mps' nor collecting the tests may import it. Whether it is
# imported is process-wide state, hence the fresh processes.
_not_macos = pytest.mark.skipif(
    backend._is_macos(), reason="the Metal backend is loaded on macOS"
)


def _run_in_fresh_process(code):
    # The device is set explicitly: the torch-CPU job runs with it set to 'cpu'.
    env = {**os.environ, "ABTEM_TORCH__DEVICE": "mps"}
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


@_not_macos
def test_mps_is_refused_off_macos_without_importing_torch():
    result = _run_in_fresh_process("""
import sys

import abtem
from abtem.core import backend

try:
    backend.check_mps_is_available()
except RuntimeError as error:
    print(error)
else:
    raise SystemExit("check_mps_is_available() did not raise")

print("TORCH_IMPORTED", "torch" in sys.modules or "abtem.core._torch" in sys.modules)
""")

    assert result.returncode == 0, result.stderr
    assert "Metal requires macOS" in result.stdout
    assert "TORCH_IMPORTED False" in result.stdout


@_not_macos
@pytest.mark.skipif(
    str(abtem.config.get("torch.device")).lower() != "mps",
    reason="torch is the configured backend (torch.device='cpu'), so loading it is intended",
)
def test_collecting_the_tests_does_not_import_torch(request):
    """Read off this run's own collection (see pytest_collection_finish in
    conftest.py) rather than collecting the suite again in a subprocess,
    which took ~15 s: it covers the tests this run collected -- all of them
    in a full run."""
    assert not request.config._abtem_torch_imported_by_collection


@pytest.mark.parametrize("version", ["2.4.0", "2.10.0", "2.13.1", "1.13.1+cpu"])
def test_torch_older_than_the_mps_floor_is_refused(version):
    with pytest.raises(RuntimeError, match=r"requires PyTorch 2\.14 or newer"):
        backend._check_torch_version_for_mps(version)


@pytest.mark.parametrize(
    "version",
    ["2.14.0", "2.14.1", "2.15.0.dev20261101", "2.14.0+cpu", "3.0.0", "weird"],
)
def test_torch_at_or_above_the_mps_floor_is_accepted(version):
    backend._check_torch_version_for_mps(version)


def test_an_old_torch_is_refused_on_the_mps_device_only(monkeypatch):
    class FakeTorchBackend:
        DEVICE = "mps"
        TorchNDArray = object
        torch_numpy = object()
        torch = SimpleNamespace(__version__="2.13.0")

        @classmethod
        def _check_available(cls):
            pass

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(backend, "tp", None)
    monkeypatch.setattr(backend, "TorchNDArray", None)
    monkeypatch.setattr(abtem.core, "_torch", FakeTorchBackend, raising=False)
    monkeypatch.setitem(sys.modules, "abtem.core._torch", FakeTorchBackend)

    with abtem.config.set({"torch.device": "mps"}):
        with pytest.raises(RuntimeError, match=r"requires PyTorch 2\.14 or newer"):
            backend.check_mps_is_available()
        assert backend.tp is None

    # The 'cpu' torch device does not use MPSGraph, so an old torch is fine there.
    with abtem.config.set({"torch.device": "cpu", "precision": "float32"}):
        assert backend.check_mps_is_available() is FakeTorchBackend.torch_numpy


@pytest.mark.parametrize("machine", ["arm64", "x86_64"])
def test_a_mac_is_left_to_torch_to_answer(monkeypatch, machine):
    """Apple silicon and Intel Macs with an AMD GPU both have PyTorch's MPS
    backend, so on macOS the request reaches it whatever the architecture."""

    class FakeTorchBackend:
        DEVICE = "mps"
        TorchNDArray = object
        torch_numpy = object()
        asked = False

        @classmethod
        def _check_available(cls):
            cls.asked = True
            raise RuntimeError("torch's answer")

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(backend, "tp", None)
    monkeypatch.setattr(backend, "TorchNDArray", None)
    monkeypatch.setattr(abtem.core, "_torch", FakeTorchBackend, raising=False)
    monkeypatch.setitem(sys.modules, "abtem.core._torch", FakeTorchBackend)

    with abtem.config.set({"torch.device": "mps"}):
        with pytest.raises(RuntimeError, match="torch's answer"):
            backend.check_mps_is_available()

    assert FakeTorchBackend.asked


@pytest.mark.parametrize(
    "name, expected",
    [
        ("mps", "mps"),
        ("metal", "mps"),
        ("torch", "mps"),
        ("MPS", "mps"),
        ("Metal", "mps"),
        ("cpu", "cpu"),
        ("gpu", "gpu"),
    ],
)
def test_the_device_names_of_the_metal_backend_are_aliases_of_mps(name, expected):
    # abtem.yaml documents 'mps', 'metal' or 'torch', and get_array_module accepts
    # them, but the chunk sizes and schedulers compare with 'mps' alone.
    assert backend.validate_device(name) == expected
    with abtem.config.set({"device": name}):
        assert backend.validate_device(None) == expected


@pytest.mark.parametrize(
    "device",
    [pytest.param(name, marks=requires_mps) for name in ("metal", "torch", "MPS")],
)
def test_a_scan_runs_on_every_name_of_the_metal_backend(device):
    probe = abtem.Probe(
        energy=100e3, semiangle_cutoff=20, gpts=64, extent=10, device=device
    )
    scan = abtem.GridScan(start=(0, 0), end=(2, 2), gpts=4)
    patterns = probe.build(scan=scan, lazy=True).diffraction_patterns().compute()
    assert patterns.shape[:2] == (4, 4)


@pytest.mark.parametrize("value", [None, 1, "cuda", "cpuu", ""], ids=repr)
def test_an_invalid_device_configuration_raises_naming_the_key(value):
    """Device-independent: the configuration 'device' is read when an object is
    made without a device."""
    import ase

    from abtem.core.backend import get_array_module

    with abtem.config.set({"device": value}):
        with pytest.raises(ValueError, match="configuration 'device'"):
            abtem.Potential(ase.Atoms("C", positions=[(1, 1, 1)], cell=(2, 2, 2)))
        with pytest.raises(ValueError, match="configuration 'device'"):
            get_array_module()


@pytest.mark.parametrize(
    "value, expected",
    [
        pytest.param("cpu", "cpu", id="cpu"),
        pytest.param("CPU", "cpu", id="CPU"),
        pytest.param("numpy", "cpu", id="numpy"),
        # the ids of the next two avoid the word the CPU-only filter deselects
        pytest.param("gpu", "gpu", id="cuda-name"),
        pytest.param("GPU", "gpu", id="cuda-name-upper"),
        pytest.param("cupy", "gpu", id="cupy"),
        pytest.param("mps", "mps", id="mps"),
        pytest.param("metal", "mps", id="metal"),
        pytest.param("Metal", "mps", id="Metal"),
        pytest.param("TORCH", "mps", id="TORCH"),
    ],
)
def test_a_valid_device_configuration_names_a_backend(value, expected):
    """Device-independent: only the name is validated, no array module is made."""
    from abtem.core.backend import validate_device

    with abtem.config.set({"device": value}):
        assert validate_device() == expected
    assert validate_device(value) == expected


@pytest.mark.parametrize("name", ["CPU", "Cpu", "numpy", "NumPy"])
@pytest.mark.parametrize("by", ["configuration", "argument"])
def test_another_spelling_of_the_cpu_runs_a_scan_as_cpu_does(name, by):
    """Device-independent: the spelling only names the CPU."""
    import ase

    atoms = ase.Atoms("C", positions=[(1, 1, 1)], cell=(2, 2, 2))
    scan = abtem.GridScan((0, 0), (2, 2), gpts=(3, 2))

    def run(device):
        kwargs = {"device": device} if by == "argument" else {}
        with abtem.config.set({"device": device} if by == "configuration" else {}):
            potential = abtem.Potential(atoms, gpts=16, **kwargs)
            probe = abtem.Probe(energy=1e5, semiangle_cutoff=20, **kwargs)
            detector = abtem.AnnularDetector(30, 80)
            measurement = probe.scan(
                potential, scan=scan, detectors=detector, lazy=True
            )
            return measurement.compute(progress_bar=False)

    np.testing.assert_array_equal(run(name).array, run("cpu").array)


@pytest.mark.parametrize("name", ["gpu", "GPU", "cupy", "CuPy"], ids=range(4))
def test_the_names_of_the_cupy_backend_are_read_in_any_case(name, monkeypatch):
    """Device-independent: a stand-in for CuPy, which the name only selects."""
    stand_in = object()
    monkeypatch.setattr(backend, "cp", stand_in)
    monkeypatch.setattr(backend, "check_cupy_is_installed", lambda: None)
    assert backend.get_array_module(name) is stand_in


@pytest.mark.parametrize("value", [None, 64, "double"], ids=repr)
def test_an_invalid_precision_configuration_raises_naming_the_key(value):
    """Device-independent: the configuration 'precision' is read when a
    calculation is set up."""
    import ase

    potential = abtem.Potential(
        ase.Atoms("C", positions=[(1, 1, 1)], cell=(2, 2, 2)), gpts=8
    )
    with abtem.config.set({"precision": value}):
        with pytest.raises(ValueError, match="configuration 'precision'"):
            abtem.PlaneWave(energy=100e3).multislice(potential)
