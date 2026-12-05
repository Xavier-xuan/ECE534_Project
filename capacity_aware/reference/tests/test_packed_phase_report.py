import pytest

from capacity_qwen.phase_profile import summarize_profile
from capacity_qwen.openbookqa_report import phase_rows


def test_breakdown_tracks_same_critical_rank_and_wall_median():
    def sample(wall, stages):
        return {"wall_ms": wall, "stage_ms": dict(zip(
            ("routing", "dispatch", "expert", "return_combine"), stages, strict=True))}
    # Wall-critical ranks alternate; the median wall-time repeat is the second.
    samples = [
        [[sample(20, (1, 12, 2, 1)), sample(7, (1, 1, 1, 1)), sample(30, (1, 1, 22, 1))]],
        [[sample(6, (1, 1, 1, 1)), sample(25, (3, 4, 9, 2)), sample(8, (1, 1, 1, 1))]],
    ]
    profile = summarize_profile(samples, "cuda")
    assert profile["critical_ranks"] == [[0, 1, 0]]
    assert profile["sweep_wall_ms"] == 25
    assert list(profile["sweep_stage_ms"].values()) == [3, 4, 9, 2]
    result = {"method": "ed_global_packed", "gamma": 1., "phase_profile": profile}
    row, = phase_rows({"results": [result]}, {"comparisons": [{"questions_per_second": 50., "total_ms": 20.}]})
    assert row["formal_sweep_ms"] == 20 and row["diagnostic_wall_ms"] == 25
    assert row["other_ms"] == pytest.approx(7)
