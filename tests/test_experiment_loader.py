from __future__ import annotations

from modules.experiments.loader import load_all_results


def test_experiment_tables_load_from_verified_sources(config):
    results = load_all_results(config)
    helmet = results["helmet"]
    other = results["other"]
    assert len(helmet["main_aligned"]) == 6
    assert list(helmet["main_aligned"]["方法"]) == [
        "A0", "A1", "A2", "A3", "A4", "A5"
    ]
    assert len(helmet["mini_imagenet"]) == 18
    assert len(other["hybrid_proxy"]) >= 5
    assert set(other["kg_baseline_test"]["algorithm"]) == {
        "astar", "bfs", "mcts"
    }
    assert other["yolo_metrics"]["mAP50"] > 0.7

