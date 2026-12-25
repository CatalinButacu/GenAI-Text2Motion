import json
from pathlib import Path

import pytest
import yaml

from text2motion.app.cli import parse_request
from text2motion.app.config.loading import load_config, load_service_config
from text2motion.app.config.schema import ProjectPathsConfig
from text2motion.app.requests.base import ServiceAddressRequest


def test_default_deployment_paths_are_portable_atomic_bundles():
    config = load_config("configs/default.yaml")

    assert config.paths.hml3d_out_dir == Path("data/HumanML3D_60fps")
    assert config.paths.tokenizer_checkpoint.name == "fsq_g8_v1024.pt"
    assert config.paths.generator_checkpoint("transformer").name.endswith("_last.pt")
    assert config.paths.generator_checkpoint("mamba").name.endswith("_last.pt")


def test_deployment_environment_overrides_are_typed(monkeypatch, tmp_path):
    dataset = tmp_path / "dataset"
    tokenizer = tmp_path / "tokenizer.pt"
    monkeypatch.setenv("TEXT2MOTION_DATASET_DIR", str(dataset))
    monkeypatch.setenv("TEXT2MOTION_TOKENIZER_CHECKPOINT", str(tokenizer))
    monkeypatch.setenv("TEXT2MOTION_SERVICE_PORT", "9012")
    monkeypatch.setenv("TEXT2MOTION_IDLE_SECONDS", "45")
    monkeypatch.setenv("TEXT2MOTION_SERVICE_HOST", "legacy.internal")
    monkeypatch.setenv("TEXT2MOTION_CONNECT_HOST", "motion.internal")

    config = load_config("configs/default.yaml")

    assert config.paths.hml3d_out_dir == dataset
    assert config.paths.tokenizer_checkpoint == tokenizer
    assert config.service.port == 9012
    assert config.service.idle_seconds == 45
    assert config.service.connect_host == "motion.internal"


def test_the_service_file_keeps_the_environment_overrides(monkeypatch, tmp_path):
    service_file = tmp_path / "service.yml"
    service_file.write_text("port: 8765\nconnect_host: 127.0.0.1\n", encoding="utf-8")
    monkeypatch.setenv("TEXT2MOTION_SERVICE_PORT", "9012")
    monkeypatch.setenv("TEXT2MOTION_CONNECT_HOST", "motion.internal")

    service = load_service_config(service_file)

    assert service.port == 9012
    assert service.connect_host == "motion.internal"


def test_health_serve_and_studio_read_the_same_service_file():
    for command in ("health", "serve", "studio"):
        request = parse_request(command, ["--service_config", "configs/service.yml"])
        assert isinstance(request, ServiceAddressRequest)
        assert request.service_config == Path("configs/service.yml")


def test_legacy_service_host_remains_a_connect_host_fallback(monkeypatch):
    monkeypatch.setenv("TEXT2MOTION_SERVICE_HOST", "legacy.internal")

    config = load_config("configs/default.yaml")

    assert config.service.connect_host == "legacy.internal"


def test_missing_model_selection_fails_loudly():
    paths = ProjectPathsConfig()

    with pytest.raises(ValueError, match="tokenizer_checkpoint_path"):
        _ = paths.tokenizer_checkpoint
    with pytest.raises(ValueError, match="generator_checkpoint_paths.transformer"):
        paths.generator_checkpoint("transformer")


def test_studio_heading_variant_is_distinct_with_the_same_weights(tmp_path):

    from text2motion.studio.session.model_registry import load_model_registry

    folder = Path("configs/generator/studio_a34")
    legacy = yaml.safe_load((folder / "rvq.yaml").read_text())
    corrected = yaml.safe_load((folder / "heading.yaml").read_text())
    assert corrected["tokenizer"].pop("stream_heading_correction") is True
    smooth = yaml.safe_load((folder / "smooth.yaml").read_text())
    assert smooth["tokenizer"].pop("stream_heading_correction") is True
    assert smooth["tokenizer"].pop("stream_drawn_codes") == 2
    assert corrected == smooth == legacy

    registry = yaml.safe_load(Path("configs/studio_thesis.yaml").read_text())
    for item in registry["models"]:
        weights = tmp_path / (item["name"] + ".pt")
        weights.touch()
        item["ckpt"] = item["tokenizer_ckpt"] = str(weights)
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(registry))
    models, _ = load_model_registry(None, path)
    for name in ("mamba", "transformer"):
        target = next(e for e in models if e.key == name + ":a34-heading")
        _, index = load_model_registry(target, path)
        assert models[index] == target
        assert load_config(target.config).tokenizer.stream_heading_correction
        smooth_target = next(e for e in models if e.key == name + ":a34-smooth")
        assert load_config(smooth_target.config).tokenizer.stream_drawn_codes == 2


def test_studio_words_entry_streams_the_scored_recipe():
    scored = yaml.safe_load(Path("configs/generator/a58/word_bias_crossing.yaml").read_text())
    live = yaml.safe_load(Path("configs/generator/studio_a58/words.yaml").read_text())
    assert live["tokenizer"].pop("stream_heading_correction") is True
    assert live["tokenizer"].pop("stream_drawn_codes") == 2
    assert live == scored
    lock = json.loads(Path("docs/project/directions/A58/test_lock.json").read_text())
    registry = yaml.safe_load(Path("configs/studio_thesis.yaml").read_text())
    entries = {e["name"]: e["ckpt"] for e in registry["models"] if e["version"] == "a58-words"}
    assert entries == lock["generators"]
