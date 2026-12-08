"""Uncensored / abliterated model detection and the --uncensored modes."""

import pytest

from whichllm.engine.ranker import rank_models
from whichllm.engine.ranking_filters import _derivative_name_penalty
from whichllm.hardware.types import GPUInfo, HardwareInfo
from whichllm.models.types import GGUFVariant, ModelInfo
from whichllm.models.uncensored import is_uncensored, model_is_uncensored


def _hardware() -> HardwareInfo:
    return HardwareInfo(
        gpus=[
            GPUInfo(
                name="Test GPU",
                vendor="nvidia",
                vram_bytes=24 * 1024**3,
                compute_capability=(8, 9),
                memory_bandwidth_gbps=900.0,
            )
        ],
        cpu_name="Test CPU",
        cpu_cores=8,
        has_avx2=True,
        ram_bytes=64 * 1024**3,
        disk_free_bytes=500 * 1024**3,
        os="linux",
    )


def _model(
    model_id: str, downloads: int = 1000, family_id: str | None = None, **kwargs
) -> ModelInfo:
    return ModelInfo(
        id=model_id,
        family_id=family_id or model_id.lower(),
        name=model_id.split("/", 1)[1],
        parameter_count=8_000_000_000,
        downloads=downloads,
        likes=100,
        gguf_variants=[
            GGUFVariant(
                filename="m-Q4_K_M.gguf",
                quant_type="Q4_K_M",
                file_size_bytes=4_700_000_000,
            )
        ],
        **kwargs,
    )


@pytest.mark.parametrize(
    "model_id",
    [
        "huihui-ai/Qwen3-8B-abliterated",
        "mlabonne/Llama-3.1-8B-Instruct-abliterated",
        "p-e-w/gemma-3-12b-it-heretic",
        "Orenguteng/Llama-3-8B-Lexi-Uncensored",
        "cognitivecomputations/Dolphin3.0-Llama3.1-8B",
        "someone/Mistral-7B-Unfiltered",
        "Goekdeniz-Guelmez/Josiefied-Qwen3-8B",
        "someone/Llama-3-Lexi-8B",
        "someone/Mistral-7B-dolphin2.6",
    ],
)
def test_detects_uncensored_names(model_id):
    assert is_uncensored(model_id)


@pytest.mark.parametrize(
    "model_id",
    [
        "Qwen/Qwen3-8B",
        "meta-llama/Llama-3.1-8B-Instruct",
        "google/gemma-3-12b-it",
        # The org name does not count, only the repository name.
        "uncensored-labs/Plain-8B",
        "someone/flexible-8B",
        # A longer word that merely starts with a marker is not one.
        "Wa1k3r/Inkling-2-Mini-NVFP4exp-Q8-draft-LexiSuite-AIO-for-AMD-RDNA",
        "someone/Dolphinfish-8B",
        "",
    ],
)
def test_ignores_ordinary_names(model_id):
    assert not is_uncensored(model_id)


def test_tag_and_base_model_count():
    assert is_uncensored("org/Clean-8B", tags=("text-generation", "uncensored"))
    assert is_uncensored("org/Clean-8B", tags=("abliterated",))
    # A converter's clean name still quantizes an abliterated repo.
    assert is_uncensored("bartowski/Clean-8B-GGUF", base_model="x/Clean-8B-abliterated")
    assert not is_uncensored("org/Clean-8B", tags=("text-generation",))


def test_model_is_uncensored_reads_catalog_fields():
    model = _model(
        "mradermacher/Thing-8B-GGUF",
        base_model="huihui-ai/Thing-8B-abliterated",
        base_model_relation="quantized",
    )
    assert model_is_uncensored(model)
    assert not model_is_uncensored(_model("Qwen/Qwen3-8B"))


def test_penalty_default_and_exemption():
    abliterated = "huihui-ai/Qwen3-8B-abliterated"
    assert _derivative_name_penalty(abliterated) == -10.0
    assert _derivative_name_penalty(abliterated, exempt_uncensored=True) == 0.0
    # Roleplay and nsfw derivatives are not about refusals: still penalized.
    assert _derivative_name_penalty("x/Foo-8B-RP", exempt_uncensored=True) == -10.0
    assert _derivative_name_penalty("x/Foo-8B-nsfw", exempt_uncensored=True) == -10.0
    assert (
        _derivative_name_penalty("x/Foo-8B-uncensored-rp", exempt_uncensored=True)
        == -10.0
    )


def _catalog() -> tuple[list[ModelInfo], dict[str, float]]:
    # An abliterated upload shares its base model's family, as most do.
    stock = _model("Qwen/Qwen3-8B", downloads=5_000_000, family_id="qwen3-8b")
    abliterated = _model(
        "huihui-ai/Qwen3-8B-abliterated",
        downloads=50_000,
        family_id="qwen3-8b",
        base_model="Qwen/Qwen3-8B",
        base_model_relation="finetune",
    )
    scores = {"Qwen/Qwen3-8B": 70.0, "huihui-ai/Qwen3-8B-abliterated": 70.0}
    return [stock, abliterated], scores


def _rank(models, scores, **kwargs):
    return rank_models(models, _hardware(), top_n=10, benchmark_scores=scores, **kwargs)


def test_default_ranking_keeps_one_row_per_family_and_it_is_the_original():
    models, scores = _catalog()
    results = _rank(models, scores)
    assert [r.model.id for r in results] == ["Qwen/Qwen3-8B"]
    assert results[0].uncensored is False


def test_default_ranking_keeps_the_penalty():
    abliterated = _model("huihui-ai/Qwen3-8B-abliterated", base_model="Qwen/Qwen3-8B")
    plain = _model("huihui-ai/Qwen3-8B-renamed", base_model="Qwen/Qwen3-8B")
    scores = {abliterated.id: 70.0, plain.id: 70.0}
    by_id = {r.model.id: r for r in _rank([abliterated, plain], scores)}
    assert by_id[plain.id].quality_score - by_id[abliterated.id].quality_score == (
        pytest.approx(10.0)
    )


def test_uncensored_lists_only_uncensored_models_even_in_a_shared_family():
    models, scores = _catalog()
    results = _rank(models, scores, uncensored=True)
    assert [r.model.id for r in results] == ["huihui-ai/Qwen3-8B-abliterated"]
    assert results[0].uncensored


def test_uncensored_drops_the_penalty():
    abliterated = _model("huihui-ai/Qwen3-8B-abliterated", base_model="Qwen/Qwen3-8B")
    scores = {abliterated.id: 70.0}
    off = _rank([abliterated], scores)[0].quality_score
    on = _rank([abliterated], scores, uncensored=True)[0].quality_score
    assert on == pytest.approx(off + 10.0)


def test_uncensored_keeps_quantized_uploads_of_uncensored_models():
    models, scores = _catalog()
    quant = _model(
        "mradermacher/Qwen3-8B-i1-GGUF",
        base_model="huihui-ai/Qwen3-8B-abliterated",
        base_model_relation="quantized",
    )
    results = _rank([*models, quant], scores, uncensored=True)
    assert results
    assert all(r.uncensored for r in results)
    assert not any(r.model.id == "Qwen/Qwen3-8B" for r in results)


def test_uncensored_with_none_in_the_catalog_is_empty():
    models, scores = _catalog()
    assert _rank(models[:1], scores, uncensored=True) == []


def _invoke_main(monkeypatch, args):
    """Run the main command with the ranking stubbed; return what it received."""
    from typer.testing import CliRunner

    from whichllm.cli import app

    captured: dict = {}

    def fake_rank_models(models, hardware, **kwargs):
        captured["uncensored"] = kwargs.get("uncensored")
        return []

    monkeypatch.setattr("whichllm.hardware.detector.detect_hardware", _hardware)
    monkeypatch.setattr("whichllm.models.index_client.load_index", lambda **_: None)
    monkeypatch.setattr("whichllm.models.cache.load_cache", lambda **_kwargs: [])
    monkeypatch.setattr("whichllm.models.benchmark.load_benchmark_cache", lambda: {})
    monkeypatch.setattr("whichllm.engine.ranker.rank_models", fake_rank_models)
    monkeypatch.setattr(
        "whichllm.output.display.display_hardware", lambda hardware: None
    )
    monkeypatch.setattr(
        "whichllm.output.display.display_ranking", lambda results, **kwargs: None
    )
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    return captured


def test_main_passes_the_uncensored_flag(monkeypatch):
    assert _invoke_main(monkeypatch, [])["uncensored"] is False
    assert _invoke_main(monkeypatch, ["--uncensored"])["uncensored"] is True


def test_json_rows_carry_the_uncensored_field(capsys):
    import json

    from whichllm.output.json_output import display_json

    models, scores = _catalog()
    display_json(_rank(models, scores, uncensored=True), _hardware())
    rows = json.loads(capsys.readouterr().out)["models"]
    assert [(r["model_id"], r["uncensored"]) for r in rows] == [
        ("huihui-ai/Qwen3-8B-abliterated", True)
    ]
    display_json(_rank(models, scores), _hardware())
    rows = json.loads(capsys.readouterr().out)["models"]
    assert [(r["model_id"], r["uncensored"]) for r in rows] == [
        ("Qwen/Qwen3-8B", False)
    ]
