"""Cardinality-only validation of centered baselines and CSID."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from .contrasts import ContrastMatrix, build_contrast_matrix
from .counts import SizeStratifiedCounts
from .estimator import fit_csid
from .ising import fit_pairwise_ising_exact
from .synthetic import _gauge_align, _mean_ci, default_alpha

SEED = 20_261_210
REPLICATES = 20
N_ITEMS = 10
FIELD_SDS = (0.0, 0.25, 0.75, 1.25)
SAMPLE_SIZES = (10_000, 100_000, 1_000_000)
SOFT_CAP_CASE = ("B2", "S", 1.25)
FINITE_CASES = (("B1", "P", 0.25), SOFT_CAP_CASE, ("B3", "Q", 1.25))
COMPARISONS = (("CSID-2", "Centered Ising"), ("CSID-2", "Centered WA-2"), ("CSID-3", "Centered WA-3"))
EPSILON = 0.5
CSID_RIDGE = 1.0
ISING_RIDGE = 1.0e-5


@dataclass(frozen=True)
class LayerCells:
    candidates: np.ndarray
    indices: np.ndarray
    presence: np.ndarray
    signs: np.ndarray
    n_sizes: int

    @classmethod
    def from_states(cls, states: np.ndarray, sizes: np.ndarray, order: int) -> LayerCells:
        candidates = np.asarray(list(combinations(range(N_ITEMS), order)), dtype=np.int32)
        focal_bits = states[:, candidates]
        patterns = focal_bits @ (1 << np.arange(order))
        rest = sizes[:, None] - focal_bits.sum(axis=2, dtype=np.int64)
        signs = np.array([(-1.0) ** (order - mask.bit_count()) for mask in range(1 << order)])
        return cls(
            candidates, ((rest << order) + patterns).T, focal_bits.prod(axis=2, dtype=np.int64),
            signs, N_ITEMS - order + 1,
        )

    def aggregate(self, state_mass: np.ndarray, epsilon: float) -> ContrastMatrix:
        n_patterns = len(self.signs)
        cells = np.stack([
            np.bincount(indices, weights=state_mass, minlength=self.n_sizes * n_patterns)
            for indices in self.indices
        ]).reshape(len(self.candidates), self.n_sizes, n_patterns)
        np.testing.assert_allclose(cells.sum(axis=(1, 2)), state_mass.sum(), rtol=0, atol=3.0e-15)
        informative = cells[:, 1:].sum(axis=2) > 0
        smooth = cells[:, 1:] + epsilon
        assert np.all(smooth > 0), "Nonpositive cell after restricting to r >= 1"
        return ContrastMatrix(
            k=self.candidates.shape[1],
            candidates=self.candidates,
            r_values=np.arange(1, self.n_sizes, dtype=np.int32),
            lambda_hat=np.where(informative, np.log(smooth) @ self.signs, 0),
            weights=np.where(informative, 1 / (1 / smooth).sum(axis=2), 0),
            n_all_total=cells[:, :, -1].sum(axis=1),
            epsilon=epsilon,
            min_rest_size=1,
            n_baskets=round(float(state_mass.sum())),
        )


def design_cases(states: np.ndarray, sizes: np.ndarray):
    """Yield exact laws and independent multinomial samples of the same laws."""
    z = np.random.default_rng(SEED).normal(size=(REPLICATES, N_ITEMS))
    m = np.arange(N_ITEMS + 1, dtype=float)
    potentials = {
        "Q": -0.2 * m * (m - 1) / 2,
        "P": default_alpha(N_ITEMS, strength=1),
        "S": -2 * np.maximum(m - 3, 0),
    }
    for potential, sigma in product(potentials, FIELD_SDS):
        alpha = potentials[potential]
        for rep, field_z in enumerate(z[:1] if sigma == 0 else z):
            field = -0.3 + sigma * field_z
            probability = softmax(states @ field + alpha[sizes])
            yield potential, potential, sigma, 0, rep, field, alpha, probability, probability

    for idx, (condition, potential, sigma) in enumerate(FINITE_CASES):
        alpha = potentials[potential]
        for rep, field_z in enumerate(z):
            field = -0.3 + sigma * field_z
            probability = softmax(states @ field + alpha[sizes])
            for n_baskets in SAMPLE_SIZES:
                rng = np.random.default_rng(np.random.SeedSequence([SEED, idx, n_baskets, rep]))
                counts = rng.multinomial(n_baskets, probability)
                yield condition, potential, sigma, n_baskets, rep, field, alpha, probability, counts


def direct_projection(table: ContrastMatrix, ridge: float) -> tuple[np.ndarray, np.ndarray]:
    """Solve the gauge-constrained normal equations after profiling out beta."""
    supported = table.weights.sum(axis=0) > 0
    w = table.weights[:, supported]
    contrast = table.lambda_hat[:, supported]
    totals = w.sum(axis=0)
    layer_mean = (w * contrast).sum(axis=0) / totals
    mu = table.mu
    gauge = mu / mu.sum()
    curvature = np.diag(mu + ridge) - (w / totals) @ w.T
    rhs = (w * (contrast - layer_mean)).sum(axis=1) / mu.sum()
    design = np.block([[curvature / mu.sum(), gauge[:, None]], [gauge[None, :], np.zeros((1, 1))]])
    theta = np.linalg.solve(design, np.append(rhs, 0))[:-1]
    beta = np.zeros_like(supported, dtype=float)
    beta[supported] = layer_mean - theta @ w / totals
    return theta, beta


def rmse_summary(rows: pd.DataFrame, keys: list[str], value: str) -> pd.DataFrame:
    results = []
    for setting, group in rows.groupby(keys, sort=True):
        mean, se, lower, upper = _mean_ci(group[value].to_numpy())
        results.append(dict(zip(keys, setting, strict=True), replicates=len(group),
                            mean=mean, mc_se=se, mc_low=lower, mc_high=upper))
    return pd.DataFrame(results)


def run_centering_validation(output: Path) -> None:
    """Fit the population laws and repeated samples, then write results and diagnostics."""
    states = ((np.arange(1, 1 << N_ITEMS)[:, None] >> np.arange(N_ITEMS)) & 1).astype(np.uint8)
    sizes = states.sum(axis=1, dtype=int)
    pairs, triples = [LayerCells.from_states(states, sizes, k) for k in (2, 3)]
    size_indicators = (sizes[:, None] == np.arange(N_ITEMS + 1)).astype(np.int64)
    settings, results, diagnostics = [], [], []
    field_vectors, state_masses = [], []
    pair_weights: list[np.ndarray] = []
    triple_weights: list[np.ndarray] = []

    for case_id, (condition, potential, sigma, n, rep, field, alpha, probability, mass) in enumerate(
        design_cases(states, sizes)
    ):
        assert np.all(probability > 0) and abs(float(probability.sum()) - 1.0) < 1.0e-14
        population = n == 0
        epsilon = 0.0 if population else EPSILON
        ridge = 0.0 if population else CSID_RIDGE
        setting = dict(case_id=case_id, condition=condition, potential=potential, sigma_h=sigma,
                       n_baskets=n, replicate=rep)
        settings.append(dict(**setting, mean_basket_size=float(mass @ sizes / mass.sum()),
                             population_mean_size=float(probability @ sizes),
                             **{f"item_{i+1}_probability": p for i, p in enumerate(probability @ states)}))
        field_vectors.append(field)
        state_masses.append(mass)

        ising = fit_pairwise_ising_exact(
            states, sample_weight=mass, min_size=1, l2=0.0 if population else ISING_RIDGE,
            polish=True, tol=1.0e-12,
        )
        assert ising.success and ising.gradient_inf_norm < 1.0e-8, (setting, ising.message, ising.gradient_inf_norm)
        np.testing.assert_array_equal(ising.pairs, pairs.candidates)
        if not population:
            assert mass.sum() == n
            by_size = mass[:, None] * size_indicators
            counts = SizeStratifiedCounts(
                n_categories=N_ITEMS, n_baskets=n, max_basket_size=N_ITEMS,
                N_by_size=by_size.sum(axis=0), singleton_by_size=states.T @ by_size,
                pair_candidates=pairs.candidates, pair_by_size=pairs.presence.T @ by_size,
                triple_candidates=triples.candidates, triple_by_size=triples.presence.T @ by_size,
            )

        for order, geometry, gauges in ((2, pairs, pair_weights), (3, triples, triple_weights)):
            direct_table = geometry.aggregate(mass, epsilon)
            max_contrast_error = float("nan")
            if population:
                table = direct_table
                max_contrast_error = float(np.max(np.abs(table.lambda_hat - np.diff(alpha, n=order)[1:])))
                assert max_contrast_error < 1.0e-10, (setting, order, max_contrast_error)
            else:
                table = build_contrast_matrix(counts, k=order, min_rest_size=1, epsilon=epsilon)
                valid = slice(1, geometry.n_sizes)
                np.testing.assert_allclose(table.lambda_hat[:, valid], direct_table.lambda_hat, rtol=0, atol=1.0e-13)
                np.testing.assert_allclose(table.weights[:, valid], direct_table.weights, rtol=1.0e-14, atol=1.0e-14)
                np.testing.assert_array_equal(table.n_all_total, direct_table.n_all_total)
                assert np.all(table.weights[:, :1] == 0) and np.all(table.weights[:, geometry.n_sizes:] == 0)

            fit = fit_csid(table, ridge=ridge, tol=1.0e-12, max_iter=2_000)
            assert fit.converged and np.all(fit.mu > 0), (setting, order, fit.n_iter)
            gauges.append(fit.gauge_weights)
            theta, beta = direct_projection(table, ridge)
            residual = table.lambda_hat - theta[:, None] - beta
            fitted_residual = table.lambda_hat - fit.theta[:, None] - fit.beta
            direct_objective = float(np.sum(table.weights * residual**2) + ridge * (theta @ theta))
            theta_error = float(np.max(np.abs(theta - fit.theta)))
            residual_error = float(np.max(np.abs(residual - fitted_residual)))
            assert theta_error < 1.0e-9 and residual_error < 1.0e-9, (setting, order, theta_error, residual_error)
            np.testing.assert_allclose(fit.objective, direct_objective, rtol=1.0e-12, atol=1.0e-12)
            diagnostics.append(dict(
                case_id=case_id, order=order, max_contrast_identity_error=max_contrast_error,
                max_csid_coefficient_error=theta_error, max_csid_residual_error=residual_error,
                alternating_objective=fit.objective, direct_objective=direct_objective, csid_iterations=fit.n_iter,
                ising_gradient_inf=ising.gradient_inf_norm if order == 2 else float("nan"),
                ising_iterations=ising.iterations if order == 2 else float("nan"),
            ))

            estimates = {
                f"Centered WA-{order}": _gauge_align(fit.raw_contrast, fit.gauge_weights),
                f"CSID-{order}": fit.theta,
            }
            if order == 2:
                estimates["Centered Ising"] = _gauge_align(ising.J, fit.gauge_weights)
            for method, estimate in estimates.items():
                gauge_mean = float(np.average(estimate, weights=fit.gauge_weights))
                rmse = float(np.sqrt(np.mean(estimate**2)))
                assert abs(gauge_mean) < 1.0e-10, (setting, order, method, gauge_mean)
                if population and (method.startswith("CSID") or potential == "Q" or sigma == 0.0):
                    assert rmse < 1.0e-10, (setting, order, method, rmse)
                results.append(dict(**setting, order=order, method=method, rmse=rmse, gauge_mean=gauge_mean))

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(settings).to_csv(output / "replicate_settings.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output / "fit_diagnostics.csv", index=False)
    np.savez_compressed(
        output / "state_masses_and_gauges.npz", states=states, field=field_vectors, state_mass=state_masses,
        pair_candidates=pairs.candidates, triple_candidates=triples.candidates,
        pair_information=pair_weights, triple_information=triple_weights,
    )
    rows = pd.DataFrame(results)
    rows.to_csv(output / "replicate_rmse.csv", index=False)
    population = rmse_summary(rows[rows.n_baskets == 0], ["potential", "sigma_h", "order", "method"], "rmse")
    finite_rows = rows[rows.n_baskets > 0]
    finite = rmse_summary(finite_rows, ["condition", "n_baskets", "order", "method"], "rmse")
    wide = finite_rows.pivot(index=["condition", "n_baskets", "replicate"], columns="method", values="rmse")
    differences = []
    for csid, comparator in COMPARISONS:
        difference = (wide[csid] - wide[comparator]).rename("difference").reset_index()
        differences.append(difference.assign(csid=csid, comparator=comparator))
    paired = rmse_summary(pd.concat(differences), ["condition", "n_baskets", "csid", "comparator"], "difference")
    population.to_csv(output / "population_rmse.csv", index=False)
    finite.to_csv(output / "finite_sample_rmse.csv", index=False)
    paired.to_csv(output / "finite_sample_paired.csv", index=False)

    source = Path(__file__).resolve().parent
    repository = source.parents[1]
    commit = ""
    if (repository / ".git").exists() and (git := shutil.which("git")):
        commit = subprocess.run(
            [git, "rev-parse", "HEAD"], cwd=repository, capture_output=True, text=True, check=False,
        ).stdout.strip()
    inputs = ("centering_validation.py", "ising.py", "contrasts.py", "estimator.py", "synthetic.py")
    metadata = dict(
        seed=SEED, replicates=REPLICATES, python=platform.python_version(), git_head=commit,
        versions={name: version(name) for name in ("numpy", "pandas", "scipy", "matplotlib")},
        sha256={name: sha256((source / name).read_bytes()).hexdigest() for name in inputs},
        epsilon=EPSILON, csid_ridge=CSID_RIDGE, ising_ridge=ISING_RIDGE,
        archive_rows="case_id in replicate_settings.csv indexes the field, state_mass, and information arrays",
        state_mass="probability masses for n_baskets=0, multinomial counts otherwise",
    )
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Validated {len(settings)} cases and wrote results to {output}.", flush=True)
