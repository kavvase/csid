import numpy as np
import pandas as pd

from csid.concordance import (
    _permuted_predictions,
    add_transfer_prediction,
    build_transfer_layers,
    external_benchmark_sweep,
    full_transfer_summary,
    weighted_ccc,
)
from csid.contrasts import ContrastMatrix
from csid.estimator import fit_csid


def test_weighted_ccc_identity_and_scale_penalty():
    y = np.asarray([-2.0, -1.0, 1.0, 2.0])
    w = np.asarray([1.0, 2.0, 2.0, 1.0])
    same = weighted_ccc(y, y, w)
    scaled = weighted_ccc(y, 2.0 * y, w)
    reversed_ = weighted_ccc(y, -y, w)
    assert np.isclose(same["ccc"], 1.0)
    assert scaled["pearson"] > 0.999
    assert scaled["ccc"] < 1.0
    assert reversed_["ccc"] < 0.0


def test_weighted_average_uses_all_h1_layers_and_residualizes_other_triples():
    candidates = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3]])
    h1_contrasts = np.array([[1.0, 2.0, 3.0], [2.0, -2.0, 1.0], [0.0, 1.0, -3.0]])
    h1_weights = np.array([[1.0, 2.0, 7.0], [3.0, 1.0, 4.0], [5.0, 2.0, 1.0]])
    h2_contrasts = np.array([[0.0, 1.0], [-2.0, 2.0], [3.0, -1.0]])
    h2_weights = np.array([[2.0, 1.0], [3.0, 1.0], [4.0, 2.0]])

    def fit(contrasts, weights):
        return fit_csid(
            ContrastMatrix(
                k=3, candidates=candidates, r_values=np.arange(contrasts.shape[1]),
                lambda_hat=contrasts, weights=weights, n_all_total=np.ones(len(candidates)),
                epsilon=0.5, min_rest_size=0, n_baskets=10,
            )
        )

    layers = build_transfer_layers(fit(h1_contrasts, h1_weights), fit(h2_contrasts, h2_weights), min_rest_size=0)
    h1_average = np.average(h1_contrasts, weights=h1_weights, axis=1)
    for q, triple in enumerate(candidates):
        key = "|".join(map(str, triple))
        other = np.arange(len(candidates)) != q
        expected = h1_average[q] + np.average(
            h2_contrasts[other] - h1_average[other, None], weights=h2_weights[other], axis=0
        )
        np.testing.assert_allclose(layers.loc[layers["candidate"].eq(key), "wa_prediction"], expected)


def test_permuted_predictions_use_all_reference_candidates():
    layers = pd.DataFrame(
        {
            "candidate": ["a", "b", "c"],
            "rest_size": [2, 2, 2],
            "h2_layer_weight": [1.0, 1.0, 1.0],
            "observed_h2_lambda": [1.0, 2.0, 9.0],
        }
    )
    prediction = _permuted_predictions(layers, {"a": 0.0, "b": 0.0, "c": 0.0})
    assert np.isclose(prediction[0], (2.0 + 9.0) / 2.0)


def test_external_transfer_is_invariant_to_common_coefficient_shift():
    layers = pd.DataFrame(
        {
            "candidate": ["0|1|2", "0|1|3", "0|2|3"],
            "rest_size": [2, 2, 2],
            "h2_layer_weight": [2.0, 1.0, 3.0],
            "observed_h2_lambda": [0.4, -0.2, 0.8],
            "information_weight": [1.0, 1.0, 1.0],
            "mu_h1": [5.0, 4.0, 3.0],
            "baseline_prediction": [0.3, 0.5, 0.1],
            "csid3_prediction": [0.35, -0.1, 0.7],
        }
    )
    candidates = np.asarray([[0, 1, 2], [0, 1, 3], [0, 2, 3]])
    theta = np.asarray([0.2, -0.1, 0.4])
    original = add_transfer_prediction(layers, candidates=candidates, theta=theta)
    shifted = add_transfer_prediction(layers, candidates=candidates, theta=theta + 7.0)
    assert np.allclose(original["pl_prediction"], shifted["pl_prediction"])

    sweep = external_benchmark_sweep(original, (1.0,))
    assert len(sweep) == 1
    assert np.isfinite(float(sweep.iloc[0]["csid_minus_pl_ccc"]))


def test_full_transfer_summary_uses_h1_only_predictions():
    layers = pd.DataFrame(
        {
            "candidate": ["a", "b", "c"],
            "mu_h1": [3.0, 2.0, 1.0],
            "information_weight": [1.0, 1.0, 1.0],
            "observed_h2_lambda": [0.0, 1.0, 2.0],
            "h1_common_prediction": [0.0, 0.0, 0.0],
            "full_transfer_prediction": [0.0, 1.0, 2.0],
            "csid3_prediction": [0.0, 1.0, 2.0],
        }
    )
    result = full_transfer_summary(layers, information_fraction=1.0)
    assert len(result) == 1
    assert np.isclose(result.iloc[0]["full_csid_ccc"], 1.0)
    assert result.iloc[0]["full_csid_minus_h1_common_ccc"] > 0
