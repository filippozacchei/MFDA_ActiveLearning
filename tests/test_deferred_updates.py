"""Training with a surrogate that changes only between subchains (`defer_updates`)."""

from __future__ import annotations

import numpy as np
import pytest
import tinyDA as tda
from scipy import stats
from tinyDA.chain import DAChain

from gp_active_mcmc.inference import ActiveGPLogLike, ActiveMCMCModel, AdaptiveSubchain
from gp_active_mcmc.inference.adaptive_subchain import (
    AdaptiveSubchainControl,
    AdaptiveSubchainState,
)
from gp_active_mcmc.inference.coarse_output import CoarseOutput
from gp_active_mcmc.inference.proposal import AdaptiveMetropolisShared
from gp_active_mcmc.inference.sampling import ChunkedMCMCConfig, sample_adaptive_active_chain


class Surrogate:
    """Variance 1 further than `reach` from every training point; the version is part of the mean."""

    def __init__(self, reach: float) -> None:
        self.X: list[np.ndarray] = []
        self.reach = reach

    def predict(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        near = any(np.linalg.norm(theta - x) < self.reach for x in self.X)
        return theta + 0.3 + 0.01 * len(self.X), np.full(theta.shape, 0.0 if near else 1.0)

    def update(self, theta: np.ndarray, y: np.ndarray) -> None:
        self.X.append(np.array(theta))


class Solver:
    def __init__(self) -> None:
        self.calls: list[np.ndarray] = []

    def __call__(self, theta: np.ndarray) -> np.ndarray:
        self.calls.append(np.array(theta))
        return np.array(theta)


def test_updates_wait_until_applied_and_skip_points_that_became_certain() -> None:
    lf, hf = Surrogate(reach=0.5), Solver()
    model = ActiveMCMCModel(lf_model=lf, hf_model=hf, gamma_threshold=0.1, defer_updates=True)

    outputs = [model.coarse(np.array([x])) for x in (0.0, 5.0, 5.1, 9.0)]
    model.fine(np.array([9.0]))
    assert all(isinstance(out, CoarseOutput) for out in outputs)
    assert lf.X == [] and len(hf.calls) == 1

    model.apply_deferred_updates()
    # The HF correction first, then the uncertain points as visited: 5.1 is near 5.0 by then.
    assert [float(x[0]) for x in lf.X] == [9.0, 0.0, 5.0]
    assert len(hf.calls) == 3


@pytest.mark.parametrize("solve", [False, True])
@pytest.mark.parametrize("length", [1, 7])
def test_every_correction_uses_one_surrogate_and_rejections_are_kept(monkeypatch: pytest.MonkeyPatch, length: int, solve: bool) -> None:
    lf, hf = Surrogate(reach=0.2), Solver()
    control = AdaptiveSubchainControl(update_every=10_000, target_error=0.1, min_subchain=1, max_subchain=50)
    hook = AdaptiveSubchain(state=AdaptiveSubchainState(subchain_length=length), control=control)
    model = ActiveMCMCModel(lf_model=lf, hf_model=hf, gamma_threshold=0.1, adaptive=hook, defer_updates=True, hf_when_uncertain=solve)
    prior = stats.multivariate_normal(np.zeros(2), np.eye(2))
    data, cov = np.array([0.5, -0.5]), 0.1 * np.eye(2)
    posterior = [
        tda.Posterior(prior, ActiveGPLogLike(data, cov), model.coarse),
        tda.Posterior(prior, tda.GaussianLogLike(data, cov), model.fine),
    ]
    starts, ends, checked = [], [], []
    accept, sample = DAChain._get_state_independent_acceptance, DAChain.sample

    def checked_accept(self: DAChain, link: object) -> float:
        for coarse in (self.chain_coarse[-(self.subchain_length + 1)], self.promoted_coarse[-1]):
            mean, var = lf.predict(coarse.parameters)  # today's surrogate
            expected = coarse.parameters if solve and var.mean() > 0.01 else mean
            np.testing.assert_array_equal(np.asarray(coarse.model_output), expected)
        checked.append(1)
        return float(accept(self, link))

    def recorded(self: DAChain, *args: object, **kwargs: object) -> None:
        starts.append(self.chain_fine[0].parameters)
        sample(self, *args, **kwargs)
        ends.append(self.chain_fine[-1].parameters)

    monkeypatch.setattr(DAChain, "_get_state_independent_acceptance", checked_accept)
    monkeypatch.setattr(DAChain, "sample", recorded)
    np.random.seed(0)
    result = sample_adaptive_active_chain(
        model=model, posterior=posterior, proposal=tda.GaussianRandomWalk(0.3 * np.eye(2)), n_coarse_evals=300,
        initial_parameters=np.zeros(2), chain_key="chain_coarse_0", config=ChunkedMCMCConfig(chain_key="chain_coarse_0"),
    )
    assert len(checked) > 10
    np.testing.assert_array_equal(np.array(starts[1:]), np.array(ends[:-1]))  # goes on from the corrected state
    assert any(not np.array_equal(e, block) for e, block in zip(ends, result.chain.samples[length - 1 :: length], strict=False))
    np.testing.assert_array_equal(result.metadata["final_state"], ends[-1])
    # Every solve is a new training point, and none is repeated.
    assert len(hf.calls) == len(lf.X) == len({tuple(x) for x in lf.X})
    assert result.chain.n_steps == 300 == len(result.chain.extras.used_hf)
    if not solve:
        assert int(np.sum(result.chain.extras.used_hf)) == len(checked)
    # The subchain length is set by the error of a surrogate that has not seen the point.
    assert len(hook.state.hf_errors) == len(checked) + 1
    assert min(hook.state.hf_errors) > 0.3 - 1e-9


def test_deferred_proposal_changes_only_when_applied_and_then_as_usual() -> None:
    usual, deferred = (
        AdaptiveMetropolisShared(C0=np.eye(2), period=10, adaptive=True, share_across_deepcopy=True) for _ in range(2)
    )
    deferred.defer_adaptation = True
    rng, x = np.random.default_rng(0), np.zeros(2)
    for proposal in (usual, deferred):
        proposal.setup_proposal(parameters=x, posterior=None)
    accepted: list[bool] = []
    for _ in range(35):
        previous, x = x, x + rng.normal(size=2)
        accepted.append(bool(rng.random() < 0.9))
        for proposal in (usual, deferred):
            proposal.adapt(parameters=x, parameters_previous=previous, accepted=accepted)
    np.testing.assert_array_equal(deferred.C, np.eye(2))
    assert deferred.scaling == 1 and usual.scaling != 1
    deferred.apply_deferred_adaptation()
    np.testing.assert_allclose(deferred.C, usual.C)
    assert deferred.scaling == usual.scaling and deferred.t == usual.t
