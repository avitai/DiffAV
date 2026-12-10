"""Tests for SceneMaskBundle PyTree invariants and masked reduction helpers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from diffav.core.masks import SceneMaskBundle


class TestSceneMaskBundle:
    """SceneMaskBundle construction, PyTree round-trip, and derived masks."""

    def test_from_step_valid_derives_agent_and_transition_masks(self) -> None:
        step_valid = jnp.array(
            [
                [True, True, False, True],
                [False, False, False, False],
                [True, True, True, True],
            ]
        )
        bundle = SceneMaskBundle.from_step_valid(
            step_valid,
            evaluated_mask=jnp.array([True, False, True]),
            scene_token_valid=jnp.array([True, False, True, False]),
        )
        assert jnp.array_equal(bundle.agent_valid, jnp.array([True, False, True]))
        assert jnp.array_equal(
            bundle.transition_valid,
            jnp.array(
                [
                    [True, False, False],
                    [False, False, False],
                    [True, True, True],
                ]
            ),
        )
        assert bool(bundle.has_valid_scene_tokens)

    def test_all_false_scene_tokens_reports_no_valid_tokens(self) -> None:
        step_valid = jnp.ones((2, 4), dtype=bool)
        bundle = SceneMaskBundle.from_step_valid(
            step_valid,
            scene_token_valid=jnp.zeros((5,), dtype=bool),
        )
        assert not bool(bundle.has_valid_scene_tokens)

    def test_pair_step_valid_excludes_self_and_invalid_neighbors(self) -> None:
        step_valid = jnp.array(
            [
                [True, True],
                [True, False],
                [False, False],
            ]
        )
        bundle = SceneMaskBundle.from_step_valid(step_valid)
        pair = bundle.pair_step_valid
        assert pair.shape == (3, 3, 2)
        # Diagonal is always False.
        assert not bool(jnp.any(jnp.diagonal(pair, axis1=0, axis2=1)))
        # Agent 0 <-> Agent 1 valid at t=0, invalid at t=1.
        assert bool(pair[0, 1, 0])
        assert not bool(pair[0, 1, 1])
        # Agent 2 is invalid at all steps.
        assert not bool(jnp.any(pair[2, :, :]))
        assert not bool(jnp.any(pair[:, 2, :]))

    def test_pytree_roundtrip_under_jit_and_vmap(self) -> None:
        bundles = jax.vmap(
            lambda mask: SceneMaskBundle.from_step_valid(
                mask, scene_token_valid=jnp.array([True, False])
            )
        )(jnp.ones((2, 3, 5), dtype=bool))

        @jax.jit
        def count_valid(b: SceneMaskBundle) -> jax.Array:
            return jnp.sum(b.step_valid.astype(jnp.int32), axis=(-2, -1))

        counts = count_valid(bundles)
        assert jnp.array_equal(counts, jnp.array([15, 15], dtype=jnp.int32))

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="agent_valid"):
            SceneMaskBundle(
                agent_valid=jnp.ones((2,), dtype=bool),
                step_valid=jnp.ones((3, 4), dtype=bool),
            )
