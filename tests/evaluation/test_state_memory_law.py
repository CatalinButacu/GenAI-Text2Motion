import torch

from text2motion.evaluation.benchmark import streaming_state_size_bytes
from text2motion.generation.contracts import GeneratorConfig
from text2motion.generation.model.generator import MotionTokenGenerator

FLOAT32 = 4


def a34_generator(backbone: str, layers: int) -> MotionTokenGenerator:
    cfg = GeneratorConfig(
        backbone=backbone,
        d_model=320,
        num_codebooks=8,
        codebook_size=1024,
        n_layers=layers,
        mamba_n_layers=layers,
        dt_rank=20,
        max_seq_len=160,
        position="rotary",
        use_end_token=True,
        use_kernel=False,
    )
    return MotionTokenGenerator(cfg).eval()


def state_bytes_per_step(generator: MotionTokenGenerator, steps: int) -> list[int]:
    state = generator.backbone.init_state(1, torch.device("cpu"))
    x = torch.zeros(1, generator.cfg.d_model)
    sizes = []
    with torch.no_grad():
        for _ in range(steps):
            _, state = generator.backbone.step(x, state)
            sizes.append(streaming_state_size_bytes(state))
    return sizes


def test_mamba_state_is_constant_and_matches_its_formula():
    generator = a34_generator("mamba", 15)
    cfg = generator.cfg
    inner = cfg.expand * cfg.d_model
    expected = 15 * inner * (cfg.d_state + cfg.d_conv - 1) * FLOAT32
    assert state_bytes_per_step(generator, 5) == [expected] * 5 == [729600] * 5


def test_transformer_cache_grows_by_key_and_value_per_layer_each_step():
    generator = a34_generator("transformer", 8)
    per_token = 2 * 8 * generator.cfg.d_model * FLOAT32
    assert per_token == 20480
    assert state_bytes_per_step(generator, 5) == [per_token * t for t in range(1, 6)]


def test_a34_twins_match_parameter_count_within_two_percent():
    counts = {
        b: sum(p.numel() for p in a34_generator(b, n).parameters())
        for b, n in (("mamba", 15), ("transformer", 8))
    }
    assert counts == {"mamba": 15553480, "transformer": 15269000}
    assert abs(counts["mamba"] - counts["transformer"]) / counts["transformer"] < 0.02
