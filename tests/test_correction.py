from itertools import combinations

import numpy as np

from csid.contrasts import build_contrast_matrix
from csid.correction import corrected_pair_fit
from csid.counts import count_for_candidates
from csid.data import SparseBasketDataset
from csid.estimator import fit_csid


def test_reweighting_counts_all_joint_occurrences_and_inherits_reference_gauge():
    baskets = np.zeros((4, 9), dtype=np.uint8)
    for row, items in zip(baskets, ([1, 8], [1, 4, 8], [0, 1, 4, 8], [0, 4]), strict=True):
        row[items] = 1
    data = SparseBasketDataset.from_dense(baskets)
    focal = (0, 1, 4, 8)
    pairs = np.asarray(list(combinations(focal, 2)))
    triples = np.asarray(list(combinations(focal, 3)))
    counts = count_for_candidates(data, pair_candidates=pairs, triple_candidates=triples)
    reference = np.arange(1, len(pairs) + 1, dtype=float)
    raw = fit_csid(build_contrast_matrix(counts, k=2, min_rest_size=0), gauge_weights=reference)
    fit3 = fit_csid(build_contrast_matrix(counts, k=3, min_rest_size=0))

    zero = corrected_pair_fit(data, counts, raw, fit3, theta_override={}, min_rest_size=0)
    expected = np.zeros_like(zero.corrected_n11)
    expected[:, :-2] = counts.pair_by_size[:, 2:]
    np.testing.assert_array_equal(zero.corrected_n11, expected)
    np.testing.assert_allclose(zero.corrected_fit.table.lambda_hat, raw.table.lambda_hat, atol=1e-12)
    np.testing.assert_allclose(zero.corrected_fit.theta, raw.theta, atol=1e-12)
    np.testing.assert_array_equal(zero.corrected_fit.gauge_weights, reference)

    result = corrected_pair_fit(
        data, counts, raw, fit3, theta_override={(8, 4, 1): np.log(2.0)}, min_rest_size=0
    )
    ix = list(combinations(focal, 2)).index((1, 8))
    np.testing.assert_allclose(result.corrected_n11[ix, :3], [1.0, 0.5, 0.5])
    assert abs(result.corrected_fit.weighted_gauge_mean) < 1e-12
