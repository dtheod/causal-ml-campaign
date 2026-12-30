import numpy as np
import pandas as pd
import pytest

from src.score import _check_predictions


def _labels() -> pd.DataFrame:
	return pd.DataFrame({"host_id": ["H1", "H2"]})


def _predictions() -> pd.DataFrame:
	return pd.DataFrame(
		{
			"host_id": ["H1", "H2"],
			"reminder_only": [0.1, 0.2],
			"discount_20": [0.0, 0.1],
			"discount_40": [0.3, 0.4],
			"free_bucket": [0.2, 0.0],
			"bundle_3": [0.1, 0.1],
		}
	)


def test_check_predictions_accepts_complete_finite_scores():
	_check_predictions(_labels(), _predictions())


@pytest.mark.parametrize(
	"mutate",
	[
		lambda p: p.drop(index=1),
		lambda p: pd.concat([p, p.iloc[[0]]], ignore_index=True),
		lambda p: p.assign(discount_20=[0.1, np.nan]),
	],
)
def test_check_predictions_rejects_bad_scores(mutate):
	with pytest.raises(ValueError):
		_check_predictions(_labels(), mutate(_predictions()))
