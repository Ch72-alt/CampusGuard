from __future__ import annotations

from modules.experiments.error_cases import (
    episode_method_metrics,
    load_episode_record,
    typical_episode_table,
)


def test_typical_episode_uses_real_predictions_and_images(config):
    table = typical_episode_table(config.fewshot_root, fold=2, shot=1)
    assert not table.empty
    episode_id = int(table.iloc[0]["episode_id"])
    metrics = episode_method_metrics(
        config.fewshot_root,
        fold=2,
        shot=1,
        episode_id=episode_id,
    )
    assert set(metrics["method"]) == {"A0", "A1", "A2", "A3", "A4", "A5"}
    record = load_episode_record(
        config.fewshot_root,
        fold=2,
        shot=1,
        episode_id=episode_id,
    )
    assert len(record["support"]) == 2
    assert len(record["query"]) == 30

