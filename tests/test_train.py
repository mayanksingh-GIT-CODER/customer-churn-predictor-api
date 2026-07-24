import pandas as pd
import pytest

from churn_predictor.train import choose_threshold


def test_threshold_does_not_default_to_flagging_everyone() -> None:
    truth = pd.Series([0, 0, 1, 1])
    probabilities = [0.1, 0.4, 0.6, 0.9]
    assert choose_threshold(truth, probabilities) == pytest.approx(0.6)
