"""Tests for the shared steering spine: sampling, scoring, gating, pairing."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffav.alignment.steering_spine import (
    build_steering_pairs,
    candidate_offroad_fractions,
    CandidatePool,
    sample_and_score,
)
from diffav.core.geometry import RoadEdges
from diffav.models.trajectory_diffusion import TrajectoryDiffusionModel
from tests.alignment.helpers import CONTEXT_DIM, FUTURE_STEPS, NUM_AGENTS


def _square_road() -> RoadEdges:
    """Counterclockwise 20x20 m square: inside is on-road."""
    square = np.array(
        [
            [-10.0, -10.0, 0.0],
            [10.0, -10.0, 0.0],
            [10.0, 10.0, 0.0],
            [-10.0, 10.0, 0.0],
            [-10.0, -10.0, 0.0],
        ]
    )
    return RoadEdges.from_polylines([square])


def _constant_position_candidates(positions: list[tuple[float, float]]) -> jax.Array:
    """One candidate per (x, y), every agent/step parked at that point."""
    candidates = []
    for x, y in positions:
        state = jnp.array([x, y, 0.0, 0.0])
        candidates.append(jnp.broadcast_to(state, (NUM_AGENTS, FUTURE_STEPS, 4)))
    return jnp.stack(candidates)


def _pool(
    rewards: list[float],
    feasible: list[bool],
) -> CandidatePool:
    """Pool with distinguishable trajectories (candidate index in x)."""
    num = len(rewards)
    trajectories = jnp.arange(num, dtype=jnp.float32)[:, None, None, None] * jnp.ones(
        (num, NUM_AGENTS, FUTURE_STEPS, 4)
    )
    return CandidatePool(
        trajectories=trajectories,
        rewards=jnp.array(rewards),
        feasible=jnp.array(feasible),
        offroad_fraction=jnp.where(jnp.array(feasible), 0.0, 1.0),
    )


def _candidate_index(trajectory: jax.Array) -> int:
    return int(trajectory[0, 0, 0])


class TestCandidateOffroadFractions:
    def test_inside_square_is_zero(self) -> None:
        fractions = candidate_offroad_fractions(
            _constant_position_candidates([(0.0, 0.0)]), _square_road()
        )
        assert float(fractions[0]) == 0.0

    def test_outside_square_is_one(self) -> None:
        fractions = candidate_offroad_fractions(
            _constant_position_candidates([(50.0, 50.0)]), _square_road()
        )
        assert float(fractions[0]) == 1.0

    def test_mixed_candidates_ordered(self) -> None:
        fractions = candidate_offroad_fractions(
            _constant_position_candidates([(0.0, 0.0), (50.0, 50.0)]), _square_road()
        )
        assert float(fractions[0]) < float(fractions[1])


class TestSampleAndScore:
    def test_pool_shapes(self, small_diffusion_model: TrajectoryDiffusionModel) -> None:
        pool = sample_and_score(
            small_diffusion_model,
            jnp.ones((NUM_AGENTS, CONTEXT_DIM)),
            num_agents=NUM_AGENTS,
            num_candidates=4,
            target_scenario="forward",
            reference_speed=10.0,
            road_edges=None,
            key=jax.random.key(0),
        )
        assert pool.trajectories.shape == (4, NUM_AGENTS, FUTURE_STEPS, 4)
        assert pool.rewards.shape == (4,)
        assert pool.feasible.shape == (4,)
        assert pool.offroad_fraction.shape == (4,)

    def test_no_road_edges_all_feasible(
        self, small_diffusion_model: TrajectoryDiffusionModel
    ) -> None:
        pool = sample_and_score(
            small_diffusion_model,
            jnp.ones((NUM_AGENTS, CONTEXT_DIM)),
            num_agents=NUM_AGENTS,
            num_candidates=3,
            target_scenario="forward",
            reference_speed=10.0,
            road_edges=None,
            key=jax.random.key(0),
        )
        assert bool(jnp.all(pool.feasible))
        assert float(jnp.max(pool.offroad_fraction)) == 0.0

    def test_candidates_differ_across_indices(
        self, small_diffusion_model: TrajectoryDiffusionModel
    ) -> None:
        pool = sample_and_score(
            small_diffusion_model,
            jnp.ones((NUM_AGENTS, CONTEXT_DIM)),
            num_agents=NUM_AGENTS,
            num_candidates=2,
            target_scenario="forward",
            reference_speed=10.0,
            road_edges=None,
            key=jax.random.key(0),
        )
        assert not jnp.array_equal(pool.trajectories[0], pool.trajectories[1])

    def test_deterministic_for_fixed_key(
        self, small_diffusion_model: TrajectoryDiffusionModel
    ) -> None:
        def run() -> CandidatePool:
            return sample_and_score(
                small_diffusion_model,
                jnp.ones((NUM_AGENTS, CONTEXT_DIM)),
                num_agents=NUM_AGENTS,
                num_candidates=2,
                target_scenario="forward",
                reference_speed=10.0,
                road_edges=None,
                key=jax.random.key(3),
            )

        first = run()
        second = run()
        assert jnp.array_equal(first.trajectories, second.trajectories)
        assert jnp.array_equal(first.rewards, second.rewards)

    def test_safety_reward_value_hashing_reuses_jit_cache(self) -> None:
        """Fresh SafetyReward instances with equal config share one JAX static cache entry."""
        from diffav.alignment.rewards import SafetyReward, SafetyRewardConfig

        cfg_a = SafetyRewardConfig(collision_weight=2.0)
        cfg_b = SafetyRewardConfig(collision_weight=2.0)
        cfg_c = SafetyRewardConfig(collision_weight=3.0)
        r_a = SafetyReward(cfg_a)
        r_b = SafetyReward(cfg_b)
        r_c = SafetyReward(cfg_c)

        assert r_a == r_b
        assert hash(r_a) == hash(r_b)
        assert r_a != r_c

        traces = 0

        def _score(trajs: jax.Array, *, reward: SafetyReward) -> jax.Array:
            nonlocal traces
            traces += 1
            return reward(trajs)

        jitted = jax.jit(_score, static_argnames=("reward",))
        trajs = jnp.zeros((2, NUM_AGENTS, FUTURE_STEPS, 4), dtype=jnp.float32)
        out_a = jitted(trajs, reward=r_a)
        out_b = jitted(trajs, reward=r_b)
        assert traces == 1
        assert jnp.array_equal(out_a, out_b)

    def test_too_few_candidates_raises(
        self, small_diffusion_model: TrajectoryDiffusionModel
    ) -> None:
        with pytest.raises(ValueError, match="num_candidates"):
            sample_and_score(
                small_diffusion_model,
                jnp.ones((NUM_AGENTS, CONTEXT_DIM)),
                num_agents=NUM_AGENTS,
                num_candidates=1,
                target_scenario="forward",
                reference_speed=10.0,
                road_edges=None,
                key=jax.random.key(0),
            )

    def test_rank01_debug_nans_safe_on_valid_and_masked_inputs(self) -> None:
        """_rank01 emits no eager NaN on all-valid inputs and guards masked division."""
        from diffav.alignment.steering_spine import (
            _rank01,  # pyright: ignore[reportPrivateUsage]
        )

        vals = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
        all_valid = jnp.array([True, True, True])
        with jax.debug_nans(True):
            ranks_all = jax.jit(_rank01)(vals, mask=all_valid)
        assert bool(jnp.all(jnp.isfinite(ranks_all)))

        partial_mask = jnp.array([True, False, True])
        ranks_partial = jax.jit(_rank01)(vals, mask=partial_mask)
        assert bool(jnp.isfinite(ranks_partial[0]))
        assert bool(jnp.isnan(ranks_partial[1]))
        assert bool(jnp.isfinite(ranks_partial[2]))


class TestBuildSteeringPairs:
    def test_chosen_outranks_rejected(self) -> None:
        pool = _pool([0.9, 0.1, 0.5, -0.3], [True, True, True, True])
        pairs = build_steering_pairs(
            pool, selection_pressure=1.0, num_pairs=1, key=jax.random.key(0)
        )
        assert pairs is not None
        chosen, rejected, margins = pairs
        assert _candidate_index(chosen[0]) == 0  # reward 0.9
        assert _candidate_index(rejected[0]) == 3  # reward -0.3
        assert float(margins[0]) == pytest.approx(1.2)

    def test_infeasible_never_chosen(self) -> None:
        # Highest reward candidate is infeasible
        pool = _pool([0.9, 0.1, 0.5], [False, True, True])
        pairs = build_steering_pairs(
            pool, selection_pressure=1.0, num_pairs=4, key=jax.random.key(0)
        )
        assert pairs is not None
        chosen, _, _ = pairs
        chosen_indices = {_candidate_index(chosen[i]) for i in range(4)}
        assert 0 not in chosen_indices

    def test_infeasible_preferred_as_rejected(self) -> None:
        pool = _pool([0.9, 0.1, 0.5], [True, False, True])
        pairs = build_steering_pairs(
            pool, selection_pressure=1.0, num_pairs=1, key=jax.random.key(0)
        )
        assert pairs is not None
        _, rejected, _ = pairs
        assert _candidate_index(rejected[0]) == 1

    def test_no_feasible_returns_none(self) -> None:
        pool = _pool([0.9, 0.1], [False, False])
        assert (
            build_steering_pairs(pool, selection_pressure=0.5, num_pairs=1, key=jax.random.key(0))
            is None
        )

    def test_zero_pressure_pairs_randomly(self) -> None:
        pool = _pool([0.9, 0.1, 0.5, -0.3], [True, True, True, True])
        pairs = build_steering_pairs(
            pool, selection_pressure=0.0, num_pairs=2, key=jax.random.key(0)
        )
        assert pairs is not None
        chosen, rejected, _ = pairs
        assert chosen.shape == (2, NUM_AGENTS, FUTURE_STEPS, 4)
        for i in range(2):
            assert _candidate_index(chosen[i]) != _candidate_index(rejected[i])

    def test_never_pairs_candidate_with_itself(self) -> None:
        # Wide pools (low pressure) overlap in the middle of the ranking
        pool = _pool([0.9, 0.1, 0.5], [True, True, True])
        pairs = build_steering_pairs(
            pool, selection_pressure=0.01, num_pairs=6, key=jax.random.key(0)
        )
        assert pairs is not None
        chosen, rejected, _ = pairs
        for i in range(6):
            assert _candidate_index(chosen[i]) != _candidate_index(rejected[i])

    def test_num_pairs_shape(self) -> None:
        pool = _pool([0.9, 0.1], [True, True])
        pairs = build_steering_pairs(
            pool, selection_pressure=1.0, num_pairs=3, key=jax.random.key(0)
        )
        assert pairs is not None
        chosen, rejected, margins = pairs
        assert chosen.shape[0] == 3
        assert rejected.shape[0] == 3
        assert margins.shape == (3,)


class TestMakeSteeringGuidance:
    def test_returns_scalar_reward(self) -> None:
        from diffav.alignment.steering_spine import make_steering_guidance

        guidance = make_steering_guidance("forward", reference_speed=10.0)
        x_0 = jnp.ones((NUM_AGENTS, FUTURE_STEPS, 4))
        reward = guidance(x_0)
        assert reward.shape == ()
        assert bool(jnp.isfinite(reward))

    def test_gradient_is_finite_and_nonzero(self) -> None:
        from diffav.alignment.steering_spine import make_steering_guidance

        guidance = make_steering_guidance("forward", reference_speed=100.0)
        x_0 = jnp.linspace(0.0, 1.0, NUM_AGENTS * FUTURE_STEPS * 4).reshape(
            NUM_AGENTS, FUTURE_STEPS, 4
        )
        grad = jax.grad(guidance)(x_0)
        assert bool(jnp.all(jnp.isfinite(grad)))
        assert float(jnp.max(jnp.abs(grad))) > 0.0


_ADV_AGENTS = 4
_ADV_STEPS = 3
_ADVERSARY = 0
_VICTIM = 1


def _adv_x0(coords: list[tuple[float, float]]) -> jax.Array:
    """Local-frame x̂₀ ``(A, T, 4)`` with each agent parked at ``(x, y)``.

    Channels are ``[x, y, heading, speed]``; heading/speed are zero, so a zero
    reference pose makes the world frame equal the local frame.
    """
    states = jnp.stack([jnp.array([x, y, 0.0, 0.0]) for x, y in coords])
    return jnp.broadcast_to(states[:, None, :], (len(coords), _ADV_STEPS, 4))


def _zero_pose() -> jax.Array:
    return jnp.zeros((_ADV_AGENTS, 3))


class TestMakeAdversarialGuidance:
    """The adversarial guidance rewards approaching the victim, feasibly.

    Grounded in STRIVE/Safe-Sim: a soft-min-over-time distance-to-victim reward,
    an off-road penalty and a non-victim collision penalty on the adversary, and
    an adversary-only gradient so only the attacker is perturbed.
    """

    def _guidance(self, **overrides: object):  # noqa: ANN202 - test-local closure type
        from diffav.alignment.steering_spine import make_adversarial_guidance

        kwargs: dict[str, object] = {
            "adversary_index": _ADVERSARY,
            "victim_index": _VICTIM,
            "reference_pose": _zero_pose(),
            "offroad_weight": 0.0,
            "other_collision_weight": 0.0,
        }
        kwargs.update(overrides)
        return make_adversarial_guidance(**kwargs)  # type: ignore[arg-type]

    def test_reward_higher_when_adversary_closer_to_victim(self) -> None:
        """Approaching the victim raises the reward."""
        guidance = self._guidance()
        # Agents: 0=adversary, 1=victim at origin, 2/3 parked far away.
        near = _adv_x0([(1.0, 0.0), (0.0, 0.0), (50.0, 50.0), (60.0, 60.0)])
        far = _adv_x0([(20.0, 0.0), (0.0, 0.0), (50.0, 50.0), (60.0, 60.0)])
        assert float(guidance(near)) > float(guidance(far))

    def test_gradient_isolated_to_adversary(self) -> None:
        """Only the adversary's rows receive gradient (adversary-only steering)."""
        guidance = self._guidance(
            road_edges=_square_road(),
            offroad_weight=1.0,
            other_collision_weight=1.0,
            other_collision_margin=5.0,
        )
        x_0 = _adv_x0([(1.0, 0.0), (0.0, 0.0), (3.0, 0.0), (2.0, 2.0)])
        grad = jax.grad(guidance)(x_0)
        assert float(jnp.max(jnp.abs(grad[_ADVERSARY]))) > 0.0
        assert float(jnp.max(jnp.abs(grad[_VICTIM]))) == 0.0
        assert float(jnp.max(jnp.abs(grad[2]))) == 0.0
        assert float(jnp.max(jnp.abs(grad[3]))) == 0.0

    def test_offroad_penalty_lowers_reward(self) -> None:
        """An off-road adversary scores below the same geometry without edges."""
        # Victim at origin; adversary far outside the 20x20 square (off-road).
        coords = [(100.0, 100.0), (0.0, 0.0), (50.0, 50.0), (60.0, 60.0)]
        x_0 = _adv_x0(coords)
        without = self._guidance()(x_0)
        with_edges = self._guidance(road_edges=_square_road(), offroad_weight=1.0)(x_0)
        assert float(with_edges) < float(without)

    def test_non_victim_collision_penalizes(self) -> None:
        """Crowding a non-victim agent lowers the reward."""
        guidance = self._guidance(other_collision_weight=1.0, other_collision_margin=5.0)
        # Adversary equally near the victim in both; agent 2 near vs far.
        crowding = _adv_x0([(1.0, 0.0), (0.0, 0.0), (1.5, 0.0), (60.0, 60.0)])
        clear = _adv_x0([(1.0, 0.0), (0.0, 0.0), (50.0, 0.0), (60.0, 60.0)])
        assert float(guidance(crowding)) < float(guidance(clear))

    def test_valid_agents_mask_excludes_padding(self) -> None:
        """A padded (invalid) neighbour does not trigger the collision penalty."""
        crowding = _adv_x0([(1.0, 0.0), (0.0, 0.0), (1.5, 0.0), (60.0, 60.0)])
        counted = self._guidance(other_collision_weight=1.0, other_collision_margin=5.0)
        masked = self._guidance(
            other_collision_weight=1.0,
            other_collision_margin=5.0,
            valid_agents=jnp.array([True, True, False, True]),
        )
        # Masking the crowding neighbour removes its penalty, raising the reward.
        assert float(masked(crowding)) > float(counted(crowding))

    def test_reference_pose_maps_to_shared_frame(self) -> None:
        """World-frame distance (not local) drives the reward via the pose.

        Identical local positions, but a reference pose that translates the
        adversary 20 m away from the victim must reduce the reward.
        """
        from diffav.alignment.steering_spine import make_adversarial_guidance

        local = _adv_x0([(0.0, 0.0), (0.0, 0.0), (50.0, 50.0), (60.0, 60.0)])
        aligned_pose = jnp.zeros((_ADV_AGENTS, 3))
        separated_pose = aligned_pose.at[_ADVERSARY, 0].set(20.0)
        aligned = make_adversarial_guidance(
            adversary_index=_ADVERSARY, victim_index=_VICTIM, reference_pose=aligned_pose
        )
        separated = make_adversarial_guidance(
            adversary_index=_ADVERSARY, victim_index=_VICTIM, reference_pose=separated_pose
        )
        assert float(aligned(local)) > float(separated(local))

    def test_reward_is_finite_scalar(self) -> None:
        """The reward is a finite scalar with all terms active."""
        guidance = self._guidance(
            road_edges=_square_road(), offroad_weight=1.0, other_collision_weight=1.0
        )
        reward = guidance(_adv_x0([(1.0, 0.0), (0.0, 0.0), (3.0, 0.0), (2.0, 2.0)]))
        assert reward.shape == ()
        assert bool(jnp.isfinite(reward))

    def test_rank01_uses_tie_invariant_average_ranks(self) -> None:
        """Tied candidates must receive equal mid-ranks with zero index bias."""
        from diffav.alignment.steering_spine import _rank01  # pyright: ignore[reportPrivateUsage]

        tied = _rank01(jnp.zeros((8,), dtype=jnp.float32))
        np.testing.assert_allclose(
            np.asarray(tied), np.full((8,), 0.5, dtype=np.float32), atol=1e-6
        )

        partial_ties = jax.jit(_rank01)(jnp.array([3.0, 1.0, 1.0, 2.0], dtype=jnp.float32))
        np.testing.assert_allclose(
            np.asarray(partial_ties),
            np.array([1.0, 1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0], dtype=np.float32),
            atol=1e-6,
        )

        singleton = _rank01(jnp.array([7.0], dtype=jnp.float32))
        np.testing.assert_allclose(np.asarray(singleton), np.array([0.5], dtype=np.float32))

        # Partial NaN omits only NaN without poisoning remaining valid entries.
        partial_nan = jax.jit(_rank01)(jnp.array([1.0, 2.0, jnp.nan, 3.0], dtype=jnp.float32))
        np.testing.assert_allclose(
            np.asarray(partial_nan),
            np.array([0.0, 0.5, np.nan, 1.0], dtype=np.float32),
            atol=1e-6,
            equal_nan=True,
        )
        # Single valid element among NaNs maps to midpoint 0.5; all-NaN stays all-NaN.
        single_valid = _rank01(jnp.array([jnp.nan, 42.0, jnp.nan], dtype=jnp.float32))
        np.testing.assert_allclose(
            np.asarray(single_valid),
            np.array([np.nan, 0.5, np.nan], dtype=np.float32),
            atol=1e-6,
            equal_nan=True,
        )
        all_nan = _rank01(jnp.array([jnp.nan, jnp.nan], dtype=jnp.float32))
        assert bool(jnp.all(jnp.isnan(all_nan)))

        # IEEE-754 infinities remain ordered unless excluded by an explicit mask.
        with_inf = _rank01(jnp.array([-jnp.inf, 0.0, jnp.inf], dtype=jnp.float32))
        np.testing.assert_allclose(
            np.asarray(with_inf), np.array([0.0, 0.5, 1.0], dtype=np.float32), atol=1e-6
        )
        masked_finite = _rank01(
            jnp.array([0.0, jnp.inf, 2.0, 0.0, -jnp.inf], dtype=jnp.float32),
            mask=jnp.array([True, False, True, True, False]),
        )
        np.testing.assert_allclose(
            np.asarray(masked_finite),
            np.array([0.25, np.nan, 1.0, 0.25, np.nan], dtype=np.float32),
            atol=1e-6,
            equal_nan=True,
        )

    def test_adversarial_victim_reward_double_where_blocks_invalid_nan_agents(self) -> None:
        """NaN positions in invalid padded agents never poison reward or adversary gradients."""
        from diffav.alignment.steering_spine import (
            adversarial_victim_reward,
            AdversarialRewardConfig,
        )

        pos = jnp.array(
            [
                [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
                [[5.0, 0.0], [5.0, 0.0], [5.0, 0.0], [5.0, 0.0]],
                [[jnp.nan, jnp.nan]] * 4,
            ],
            dtype=jnp.float32,
        )
        valid_agents = jnp.array([True, True, False])
        cfg = AdversarialRewardConfig()
        reward = adversarial_victim_reward(
            pos, adversary_index=0, victim_index=1, valid_agents=valid_agents, config=cfg
        )
        grad = jax.grad(
            lambda p: adversarial_victim_reward(
                p, adversary_index=0, victim_index=1, valid_agents=valid_agents, config=cfg
            )
        )(pos)
        assert bool(jnp.isfinite(reward))
        assert bool(jnp.all(jnp.isfinite(grad[:2])))
        assert bool(jnp.all(grad[2] == 0.0))

        # Precomputed adversary_road_signed_distances matches inline road-edge scan.
        from diffav.core.geometry import signed_distances_to_road_edges

        edges = _square_road()
        precomputed_signed = signed_distances_to_road_edges(pos[0], edges)
        r_inline = adversarial_victim_reward(
            pos,
            adversary_index=0,
            victim_index=1,
            road_edges=edges,
            valid_agents=valid_agents,
            config=cfg,
        )
        r_shared = adversarial_victim_reward(
            pos,
            adversary_index=0,
            victim_index=1,
            road_edges=edges,
            valid_agents=valid_agents,
            config=cfg,
            adversary_road_signed_distances=precomputed_signed,
        )
        assert float(r_shared) == pytest.approx(float(r_inline), rel=1e-6, abs=1e-6)
