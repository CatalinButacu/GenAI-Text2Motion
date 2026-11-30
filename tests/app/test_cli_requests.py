from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import get_args

import pytest
import torch

from text2motion.app import cli
from text2motion.app.cli import COMMANDS, parse_request
from text2motion.app.requests.evaluate import BenchmarkRequest
from text2motion.app.runtime.context import ApplicationBootstrap
from text2motion.app.runtime.environment import resolve_device
from text2motion.evaluation.contracts import StreamingBenchmarkProtocol


def test_benchmark_request_has_the_protocol_defaults():
    request = parse_request("benchmark", [])
    assert isinstance(request, BenchmarkRequest)
    assert request.horizons == StreamingBenchmarkProtocol().horizons
    assert request.config == Path("configs/default.yaml")
    assert request.report is None


def test_benchmark_request_reads_typed_values():
    request = parse_request(
        "benchmark", ["--horizons", "[4, 8]", "--device", "cpu", "--report", "out/bench.json"]
    )
    assert isinstance(request, BenchmarkRequest)
    assert request.horizons == (4, 8)
    assert request.device == "cpu"
    assert request.report == Path("out/bench.json")


def test_benchmark_request_rejects_a_wrong_type():
    with pytest.raises(SystemExit):
        parse_request("benchmark", ["--warmup", "many"])


def test_train_generator_has_no_option_to_select_on_the_test_split():
    required = [
        "--config",
        "configs/default.yaml",
        "--backbone",
        "mamba",
        "--overfit_gate",
        "g.json",
    ]
    parse_request("train-generator", required)

    with pytest.raises(SystemExit):
        parse_request("train-generator", [*required, "--eval_split", "test"])


@pytest.mark.parametrize("backbone", ["mamba", "transformer"])
def test_generator_ce_patience_defaults_to_six_and_can_be_explicitly_disabled(backbone):
    required = ["--config", "c.yaml", "--backbone", backbone, "--overfit_gate", "g.json"]
    assert parse_request("train-generator", required).model_dump()["val_ce_patience"] == 6
    assert (
        parse_request("train-generator", [*required, "--val_ce_patience", "0"]).model_dump()[
            "val_ce_patience"
        ]
        == 0
    )
    with pytest.raises(SystemExit):
        parse_request("train-generator", [*required, "--val_ce_patience", "-1"])


def test_each_request_field_has_a_help_text():
    for command in COMMANDS.values():
        for name, field in command.request_model.model_fields.items():
            assert field.description, f"{command.request_model.__name__}.{name} has no help text"


def test_tokenize_request_needs_a_config():
    with pytest.raises(SystemExit):
        parse_request("tokenize", [])


def test_tokenize_request_reads_paths():
    request = parse_request("tokenize", ["--config", "c.yaml", "--token_pack", "data/t.npz"])
    assert request.model_dump()["config"] == Path("c.yaml")
    assert request.model_dump()["token_pack"] == Path("data/t.npz")


def test_health_request_defaults_to_the_config_address():
    request = parse_request("health", ["--port", "9000"])
    assert request.model_dump() == {
        "config": Path("configs/default.yaml"),
        "host": None,
        "port": 9000,
        "service_config": Path("configs/service.yml"),
    }


def test_enum_flags_read_the_lower_case_value():
    request = parse_request(
        "train-generator",
        [
            "--config",
            "c.yaml",
            "--backbone",
            "mamba",
            "--overfit_gate",
            "g.json",
        ],
    )
    dumped = request.model_dump()
    assert dumped["backbone"].name == "MAMBA"


def test_a_flag_without_a_value_is_true():
    arguments = ["--config", "c.yaml", "--backbone", "mamba", "--overfit_gate", "g.json"]
    assert parse_request("train-generator", arguments).model_dump()["resume"] is False
    with_flags = parse_request("train-generator", [*arguments, "--resume", "--fresh_selection"])
    assert with_flags.model_dump()["resume"] is True
    assert with_flags.model_dump()["fresh_selection"] is True


REQUIRED_FLAGS = MappingProxyType(
    {
        "run": ("--workflow", "data", "--root", "r"),
        "tokenize": ("--config", "c.yaml"),
        "train-tokenizer": ("--config", "c.yaml", "--tokenizer", "fsq"),
        "sanity-overfit": (
            "--config",
            "c.yaml",
            "--backbone",
            "mamba",
            "--tokenizer_ckpt",
            "t.pt",
            "--overfit_gate",
            "g.json",
        ),
        "train-generator": (
            "--config",
            "c.yaml",
            "--backbone",
            "mamba",
            "--overfit_gate",
            "g.json",
        ),
        "pretrain": ("--config", "c.yaml", "--backbone", "transformer"),
    }
)


def test_every_command_parses_its_defaults_or_asks_for_required_flags():
    for command in COMMANDS:
        assert parse_request(command, list(REQUIRED_FLAGS.get(command, ()))) is not None


def enum_fields(command: str) -> list[tuple[str, type[Enum]]]:
    fields = []
    for name, field in COMMANDS[command].request_model.model_fields.items():
        for candidate in (field.annotation, *get_args(field.annotation)):
            if isinstance(candidate, type) and issubclass(candidate, Enum):
                fields.append((name, candidate))
    return fields


@pytest.mark.parametrize("command", list(COMMANDS))
def test_every_enum_flag_reads_each_lower_case_value(command):
    required = list(REQUIRED_FLAGS.get(command, ()))
    for name, enum_class in enum_fields(command):
        for member in enum_class:
            parsed = parse_request(command, [*required, f"--{name}", str(member.value)])
            assert parsed.model_dump()[name] is member, f"{command} --{name} {member.value}"


def fail(app, request):
    raise RuntimeError("boom")


@pytest.mark.parametrize("failure_logs", [True, False])
def test_a_failed_command_is_logged_only_when_failure_logs_is_on(
    tmp_path, monkeypatch, caplog, failure_logs
):
    config = tmp_path / "config.yaml"
    config.write_text(
        f"device: cpu\ndeterministic: false\nfailure_logs: {str(failure_logs).lower()}\n",
        encoding="utf-8",
    )

    failing = cli.Command(
        "text2motion.app.requests.evaluate:BenchmarkRequest",
        "tests.app.test_cli_requests:fail",
        "always fails",
    )
    monkeypatch.setattr(cli, "COMMANDS", MappingProxyType({**cli.COMMANDS, "benchmark": failing}))
    monkeypatch.setattr(cli, "configure_logging", lambda level: None)

    with pytest.raises(RuntimeError, match="boom"):
        cli.main(["benchmark", "--config", str(config)])

    assert ("command benchmark failed" in caplog.text) == failure_logs


def test_detect_anomaly_follows_the_config(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("device: cpu\ndeterministic: false\ndetect_anomaly: true\n", encoding="utf-8")
    try:
        ApplicationBootstrap.from_config(config)
        assert torch.is_anomaly_enabled()
    finally:
        torch.autograd.set_detect_anomaly(False)


def test_a_cuda_config_without_cuda_raises(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        resolve_device("cuda")
    assert resolve_device("cuda", "cpu") == "cpu"
