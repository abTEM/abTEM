"""Registry contract: case ids, params, source validation, case hash."""

import textwrap

import pytest
from abtem_bench import registry
from abtem_bench.registry import CaseDefinitionError, CaseId, Tier, Variant, case


def _tiers(**extra):
    return {
        "quick": Tier(gpts=(8, 8), reps=(1, 1, 1), **extra),
        "standard": Tier(gpts=(16, 16), reps=(1, 1, 2), **extra),
        "large": Tier(gpts=(32, 32), reps=(2, 2, 2), devices=("gpu",), **extra),
    }


@pytest.fixture
def clean_registry(monkeypatch):
    monkeypatch.setattr(registry, "REGISTRY", {})
    return registry.REGISTRY


def test_case_id_roundtrip():
    for text in ("stem.haadf@quick/cpu", "stem.haadf[order1]@large/gpu"):
        assert str(CaseId.parse(text)) == text
    assert CaseId.parse("a.b@quick/cpu").variant == "default"
    with pytest.raises(ValueError):
        CaseId.parse("not an id")


def test_case_filename_is_filesystem_safe():
    cid = CaseId.parse("stem.haadf[order1]@quick/gpu")
    assert "/" not in cid.filename


def test_register_merges_tier_and_variant_params(clean_registry):
    @case("demo.one", tiers=_tiers(chunk=4), variants={"eager": Variant(lazy=False)})
    def demo(p, device):
        return lambda: None

    c = clean_registry["demo.one"]
    p = c.params("quick", "eager", "cpu")
    assert (p.gpts, p.chunk, p.lazy, p.device, p.tier, p.variant) == (
        (8, 8),
        4,
        False,
        "cpu",
        "quick",
        "eager",
    )
    assert c.params("quick", "default", "cpu").lazy is True
    ids = [str(i) for i in c.ids("large", ("cpu", "gpu"))]
    assert ids == ["demo.one@large/gpu", "demo.one[eager]@large/gpu"]


def test_register_rejects_bad_declarations(clean_registry):
    with pytest.raises(CaseDefinitionError, match="missing tiers"):
        case("demo.two", tiers={"quick": Tier()})(lambda p, d: None)
    with pytest.raises(CaseDefinitionError, match="group.name"):
        case("nodot", tiers=_tiers())(lambda p, d: None)
    with pytest.raises(CaseDefinitionError, match="warmup"):
        case("demo.three", tiers=_tiers(), warmup="sometimes")(lambda p, d: None)
    with pytest.raises(CaseDefinitionError, match="compares as unknown"):
        case("demo.four", tiers=_tiers(), variants={"x": Variant(compare_as="y")})(
            lambda p, d: None
        )
    case("demo.five", tiers=_tiers())(lambda p, d: None)
    with pytest.raises(CaseDefinitionError, match="twice"):
        case("demo.five", tiers=_tiers())(lambda p, d: None)


def test_a_tier_warmup_overrides_the_cases_on_the_devices_it_names(clean_registry):
    tiers = _tiers()
    tiers["standard"] = Tier(warmup={"cpu": "cold_only"})
    tiers["large"] = Tier(devices=("gpu",), warmup={"gpu": "warm_only"})
    case("demo.six", tiers=tiers, warmup="cold_and_warm")(lambda p, d: None)
    c = clean_registry["demo.six"]
    assert c.warmup_for("quick", "cpu") == "cold_and_warm"
    assert c.warmup_for("standard", "cpu") == "cold_only"
    assert c.warmup_for("standard", "gpu") == "cold_and_warm"
    assert c.warmup_for("large", "gpu") == "warm_only"


@pytest.mark.parametrize(
    "warmup, devices",
    [
        ({"cpu": "sometimes"}, ("cpu", "gpu")),
        ({"tpu": "cold_only"}, ("cpu", "gpu")),
        ({"cpu": "cold_only"}, ("gpu",)),
        ("cold_only", ("cpu", "gpu")),
    ],
)
def test_an_invalid_tier_warmup_is_refused(warmup, devices):
    with pytest.raises(CaseDefinitionError, match="tier warmup"):
        Tier(devices=devices, warmup=warmup)


def test_standard_stem_is_timed_cold_only_on_cpu_alone():
    c = registry.load_cases()["stem.multidetector"]
    assert c.warmup_for("standard", "cpu") == "cold_only"
    assert c.warmup_for("standard", "gpu") == "cold_and_warm"
    assert c.warmup_for("quick", "cpu") == "cold_and_warm"


def test_a_variant_exists_only_in_the_tiers_it_names(clean_registry):
    @case(
        "demo.tiered",
        tiers=_tiers(),
        variants={"eager": Variant(lazy=False, tiers=("quick",))},
    )
    def demo(p, device):
        return lambda: None

    c = clean_registry["demo.tiered"]
    assert [str(i) for i in c.ids("quick", ("cpu",))] == [
        "demo.tiered@quick/cpu",
        "demo.tiered[eager]@quick/cpu",
    ]
    assert [str(i) for i in c.ids("large", ("gpu",))] == ["demo.tiered@large/gpu"]
    with pytest.raises(CaseDefinitionError, match="names tiers"):
        case(
            "demo.badtier",
            tiers=_tiers(),
            variants={"x": Variant(tiers=("huge",))},
        )(lambda p, d: None)


def test_eager_stem_is_left_out_of_the_large_tier():
    c = registry.load_cases()["stem.multidetector"]
    large = [i.variant for i in c.ids("large", ("gpu",))]
    assert "eager" not in large and "auto" in large
    assert "eager" in [i.variant for i in c.ids("standard", ("gpu",))]


def test_validate_sources_rejects_sampling_keyword_but_not_prose(tmp_path):
    good = tmp_path / "good.py"
    good.write_text(
        textwrap.dedent(
            '''
            """Never pass sampling= here; the docstring may say so."""
            def f(Potential):
                return Potential(gpts=(8, 8))  # sampling= in a comment is fine
            '''
        )
    )
    registry.validate_case_sources(tmp_path)
    scan = tmp_path / "scan.py"
    scan.write_text("def f(GridScan):\n    return GridScan(sampling=0.5)\n")
    registry.validate_case_sources(tmp_path)  # a scan's sampling is allowed
    bad = tmp_path / "bad.py"
    bad.write_text("def f(Potential):\n    return Potential(sampling=0.05)\n")
    with pytest.raises(CaseDefinitionError, match="bad.py:2"):
        registry.validate_case_sources(tmp_path)
    bad.write_text('def f(Probe):\n    return Probe(**{"sampling": 0.05})\n')
    with pytest.raises(CaseDefinitionError, match="bad.py:2"):
        registry.validate_case_sources(tmp_path)


def test_case_hash_tracks_case_sources(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    h1 = registry.case_hash([tmp_path / "a.py"])
    assert registry.case_hash([tmp_path / "a.py"]) == h1
    (tmp_path / "a.py").write_text("x = 2\n")
    assert registry.case_hash([tmp_path / "a.py"]) != h1


def test_case_hash_covers_the_modules_that_shape_a_case():
    names = {p.name for p in registry.case_files()}
    assert {"fixtures.py", "presets.py", "registry.py", "worker.py"} <= names
    assert {"hrtem.py", "stem.py", "potentials.py", "diffraction.py"} <= names
    assert "compare.py" not in names and "cli.py" not in names


def test_an_exact_variant_id_selects_itself():
    reg = registry.load_cases()
    only = ["stem.multidetector[order1]@quick/cpu"]
    ids = registry.select_ids(reg, "quick", ["cpu"], only=only)
    assert [str(i) for i in ids] == only
    assert not registry.glob_match("stem.multidetector@quick/cpu", only[0])
    assert registry.glob_match("stem.multidetector[eager]@quick/cpu", "stem.*@*/cpu")


def test_shipped_cases_load_and_pass_validation():
    reg = registry.load_cases()
    assert {
        "potential.infinite",
        "hrtem.exitwave",
        "stem.multidetector",
        "diffraction.cbed",
    } <= set(reg)
    ids = registry.select_ids(reg, "quick", ["cpu"], only=["stem.*"])
    assert all(i.name == "stem.multidetector" for i in ids)
    assert len(registry.select_ids(reg, "quick", ["cpu"], tags=["v1.1"])) >= 4


def test_every_variant_fixing_the_propagator_order_declares_requires():
    """``algorithm_order`` makes ``multislice_kwargs`` import
    ``FourierMultislice``, which older refs lack."""
    ordered = [
        f"{c.name}[{v}]"
        for c in registry.load_cases().values()
        for v, var in c.variants.items()
        if "algorithm_order" in var.params and var.requires is None
    ]
    assert ordered == []


def test_has_fourier_multislice_reads_the_refs_multislice_module():
    from types import SimpleNamespace

    from abtem_bench.fixtures import has_fourier_multislice

    new = SimpleNamespace(multislice=SimpleNamespace(FourierMultislice=object))
    old = SimpleNamespace(multislice=SimpleNamespace())
    assert has_fourier_multislice(new) and not has_fourier_multislice(old)
