from pathlib import Path

import pytest

from uplift.config import load_config, project_path
from uplift.flows import data_flow, evaluate_flow, train_flow
from uplift.train import list_decision_learners, list_ranking_learners


def test_train_flow_lists_candidates():
    cfg = load_config()
    ranking = list_ranking_learners(cfg)
    decision = list_decision_learners(cfg)
    assert "s_learner" in ranking
    assert "uplift_random_forest_KL" in ranking
    assert "s_learner" in decision
    assert "uplift_random_forest_KL" not in decision
    assert train_flow.name == "train"
    assert evaluate_flow.name == "evaluate"


def test_data_flow_tracks_schema():
    cfg = load_config()
    path = project_path(cfg.data.raw_csv)
    if not Path(path).exists():
        pytest.skip(f"raw CSV missing at {path}")
    result = data_flow()
    assert result["n_rows"] == 60000
    assert result["n_columns"] == 54
