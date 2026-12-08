from itertools import pairwise

import pytest

from miniprover.training.schedule import wsd_lr

MAX_LR, MIN_LR = 1e-3, 1e-4
TOTAL, WARMUP, DECAY = 100, 10, 20  # stable on steps 10..79, decay on 80..99


def lr(step: int, **overrides: int | float) -> float:
    kwargs: dict[str, int | float] = {
        "max_lr": MAX_LR,
        "min_lr": MIN_LR,
        "total_steps": TOTAL,
        "warmup_steps": WARMUP,
        "decay_steps": DECAY,
    }
    kwargs.update(overrides)
    return wsd_lr(step, **kwargs)  # type: ignore[arg-type]


class TestWarmup:
    def test_ramps_linearly_from_the_first_step(self) -> None:
        assert lr(0) == pytest.approx(MAX_LR / WARMUP)
        assert lr(4) == pytest.approx(MAX_LR * 5 / WARMUP)

    def test_reaches_max_lr_on_the_last_warmup_step(self) -> None:
        assert lr(WARMUP - 1) == pytest.approx(MAX_LR)

    def test_no_warmup_starts_at_max_lr(self) -> None:
        assert lr(0, warmup_steps=0) == pytest.approx(MAX_LR)


class TestStable:
    @pytest.mark.parametrize("step", [WARMUP, 50, TOTAL - DECAY - 1])
    def test_holds_max_lr(self, step: int) -> None:
        assert lr(step) == pytest.approx(MAX_LR)

    def test_no_decay_holds_max_lr_to_the_end(self) -> None:
        assert lr(TOTAL - 1, decay_steps=0) == pytest.approx(MAX_LR)


class TestDecay:
    def test_starts_just_below_max_lr(self) -> None:
        start = TOTAL - DECAY
        assert lr(start) == pytest.approx(MAX_LR - (MAX_LR - MIN_LR) / DECAY)

    def test_is_linear(self) -> None:
        start = TOTAL - DECAY
        steps = [lr(s) for s in range(start, TOTAL)]
        diffs = [b - a for a, b in pairwise(steps)]
        assert diffs == pytest.approx([diffs[0]] * len(diffs))
        assert diffs[0] < 0

    def test_reaches_min_lr_on_the_last_step(self) -> None:
        assert lr(TOTAL - 1) == pytest.approx(MIN_LR)

    def test_stays_at_min_lr_after_the_run(self) -> None:
        assert lr(TOTAL) == pytest.approx(MIN_LR)
        assert lr(TOTAL + 50) == pytest.approx(MIN_LR)

    def test_warmup_and_decay_may_fill_the_whole_run(self) -> None:
        values = [lr(s, total_steps=30, warmup_steps=10, decay_steps=20) for s in range(30)]
        assert max(values) == pytest.approx(MAX_LR)
        assert values[-1] == pytest.approx(MIN_LR)


class TestValidation:
    @pytest.mark.parametrize(
        ("step", "overrides", "name"),
        [
            pytest.param(-1, {}, "step", id="negative-step"),
            pytest.param(0, {"warmup_steps": -1}, "warmup_steps", id="negative-warmup"),
            pytest.param(0, {"decay_steps": -1}, "decay_steps", id="negative-decay"),
            pytest.param(0, {"warmup_steps": 60, "decay_steps": 50}, "total_steps", id="overfull"),
        ],
    )
    def test_rejects_an_impossible_schedule(
        self, step: int, overrides: dict[str, int], name: str
    ) -> None:
        with pytest.raises(ValueError, match=name):
            lr(step, **overrides)
