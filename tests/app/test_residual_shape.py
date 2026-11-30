import dataclasses
from pathlib import Path

import pytest

from text2motion.app.config.loading import load_config
from text2motion.app.config.validation import require_matching_residual_shape
from text2motion.tokenization.contracts import TokenizerKind

REPO = Path(__file__).resolve().parents[2]


def residual_config(**rvq_values):
    config = load_config(REPO / "configs" / "base.yaml")
    tokenizer = dataclasses.replace(config.tokenizer, kind=TokenizerKind.RESIDUAL_VECTOR)
    shape = {
        "downsample": tokenizer.downsample,
        "width": tokenizer.width,
        "n_resblocks": tokenizer.n_resblocks,
    }
    rvq = dataclasses.replace(config.rvq_baseline, **(shape | rvq_values))
    return dataclasses.replace(config, tokenizer=tokenizer, rvq_baseline=rvq)


def test_matching_residual_shape_passes():
    require_matching_residual_shape(residual_config(), "test")


@pytest.mark.parametrize("field", ["num_quantizers", "downsample", "width", "n_resblocks"])
def test_differing_residual_shape_fails_loud(field):
    config = residual_config()
    changed = residual_config(**{field: getattr(config.rvq_baseline, field) + 2})
    with pytest.raises(ValueError, match=field):
        require_matching_residual_shape(changed, "test")


@pytest.mark.parametrize("path", sorted((REPO / "configs" / "tokenizer").glob("*rvq*.yaml")))
def test_old_residual_configs_still_load(path):
    assert load_config(path).tokenizer.kind in set(TokenizerKind)
