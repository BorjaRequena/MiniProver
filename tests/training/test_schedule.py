"""WSD schedule: linear warmup to max_lr from the first step, a flat stable phase,
then a linear decay that reaches min_lr exactly on the last step.

With the constants below, steps 0..9 warm up, 10..79 are stable and 80..99 decay.
"""

from itertools import pairwise

import pytest

from miniprover.training.schedule import wsd_lr

MAX_LR, MIN_LR = 1e-3, 1e-4
TOTAL, WARMUP, DECAY = 100, 10, 20
DECAY_START = TOTAL - DECAY


def lr(
    step: int, *, total_steps: int = TOTAL, warmup_steps: int = WARMUP, decay_steps: int = DECAY
) -> float:
    return wsd_lr(
        step,
        max_lr=MAX_LR,
        min_lr=MIN_LR,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
    )


class TestWarmup:
    @pytest.mark.parametrize("step", [0, WARMUP // 2])
    def test_ramps_linearly_counting_the_current_step(self, step: int) -> None:
        assert lr(step) == pytest.approx(MAX_LR * (step + 1) / WARMUP)

    def test_reaches_max_lr_on_the_last_warmup_step(self) -> None:
        assert lr(WARMUP - 1) == pytest.approx(MAX_LR)

    def test_no_warmup_starts_at_max_lr(self) -> None:
        assert lr(0, warmup_steps=0) == pytest.approx(MAX_LR)


class TestStable:
    @pytest.mark.parametrize("step", [WARMUP, (WARMUP + DECAY_START) // 2, DECAY_START - 1])
    def test_holds_max_lr(self, step: int) -> None:
        assert lr(step) == pytest.approx(MAX_LR)

    def test_no_decay_holds_max_lr_to_the_end(self) -> None:
        assert lr(TOTAL - 1, decay_steps=0) == pytest.approx(MAX_LR)


class TestDecay:
    def test_its_first_step_already_takes_one_decrement(self) -> None:
        decrement = (MAX_LR - MIN_LR) / DECAY
        assert lr(DECAY_START) == pytest.approx(MAX_LR - decrement)

    def test_is_linear(self) -> None:
        values = [lr(step) for step in range(DECAY_START, TOTAL)]
        diffs = [b - a for a, b in pairwise(values)]
        assert diffs == pytest.approx([diffs[0]] * len(diffs))
        assert diffs[0] < 0

    def test_reaches_min_lr_on_the_last_step(self) -> None:
        assert lr(TOTAL - 1) == pytest.approx(MIN_LR)

    @pytest.mark.parametrize("step", [TOTAL, 2 * TOTAL])
    def test_stays_at_min_lr_after_the_run(self, step: int) -> None:
        assert lr(step) == pytest.approx(MIN_LR)

    def test_warmup_and_decay_may_fill_the_whole_run(self) -> None:
        total = WARMUP + DECAY
        values = [lr(step, total_steps=total) for step in range(total)]
        assert values[WARMUP - 1] == pytest.approx(MAX_LR)
        assert values[-1] == pytest.approx(MIN_LR)


class TestValidation:
    @pytest.mark.parametrize(
        ("step", "overrides", "name"),
        [
            pytest.param(-1, {}, "step", id="negative-step"),
            pytest.param(0, {"warmup_steps": -1}, "warmup_steps", id="negative-warmup"),
            pytest.param(0, {"decay_steps": -1}, "decay_steps", id="negative-decay"),
            pytest.param(
                0, {"warmup_steps": TOTAL, "decay_steps": 1}, "total_steps", id="overfull"
            ),
        ],
    )
    def test_rejects_an_impossible_schedule(
        self, step: int, overrides: dict[str, int], name: str
    ) -> None:
        with pytest.raises(ValueError, match=name):
            lr(step, **overrides)
