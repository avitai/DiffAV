"""Tests for shared configuration validators in core.config."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import diffav.core as diffav_core
from diffav.core.config import (
    VALID_SPLITS,
    validate_non_negative,
    validate_positive,
    validate_positive_int,
    validate_transformer_fields,
)


class TestValidatePositive:
    """validate_positive rejects non-positive, non-finite, and boolean values."""

    def test_positive_value_passes(self) -> None:
        validate_positive("batch_size", 4)

    def test_zero_rejected(self) -> None:
        with pytest.raises(ValueError, match="batch_size"):
            validate_positive("batch_size", 0)

    def test_negative_rejected(self) -> None:
        with pytest.raises(ValueError, match="learning_rate"):
            validate_positive("learning_rate", -0.1)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_rejected(self, bad: float) -> None:
        with pytest.raises(ValueError, match="collision_threshold"):
            validate_positive("collision_threshold", bad)

    @pytest.mark.parametrize("bad", [True, False])
    def test_bool_rejected(self, bad: bool) -> None:
        with pytest.raises(TypeError, match="bool"):
            validate_positive("batch_size", bad)


class TestValidateNonNegative:
    """validate_non_negative rejects negative, non-finite, and boolean values."""

    def test_zero_and_positive_pass(self) -> None:
        validate_non_negative("weight", 0.0)
        validate_non_negative("weight", 2.5)

    @pytest.mark.parametrize("bad", [-1e-6, float("nan"), float("inf"), float("-inf")])
    def test_negative_or_non_finite_rejected(self, bad: float) -> None:
        with pytest.raises(ValueError, match="weight"):
            validate_non_negative("weight", bad)

    def test_bool_rejected(self) -> None:
        with pytest.raises(TypeError, match="bool"):
            validate_non_negative("weight", False)


class TestValidatePositiveInt:
    """validate_positive_int enforces PEP 357 integer scalars >= 1 and rejects bool/float."""

    def test_positive_int_passes(self) -> None:
        assert validate_positive_int("hidden_dim", 32) == 32

    def test_zero_or_negative_rejected(self) -> None:
        with pytest.raises(ValueError, match="hidden_dim"):
            validate_positive_int("hidden_dim", 0)

    @pytest.mark.parametrize("bad", [True, False, 1.5])
    def test_bool_and_float_rejected(self, bad: object) -> None:
        with pytest.raises(TypeError, match="hidden_dim"):
            validate_positive_int("hidden_dim", bad)  # type: ignore[arg-type]


class TestValidateTransformerFields:
    """validate_transformer_fields enforces positivity and head divisibility."""

    def test_valid_fields_pass(self) -> None:
        validate_transformer_fields(64, 8)

    def test_indivisible_heads_rejected(self) -> None:
        with pytest.raises(ValueError, match="divisible"):
            validate_transformer_fields(64, 7)

    def test_extra_positive_fields_checked(self) -> None:
        with pytest.raises(ValueError, match="num_layers"):
            validate_transformer_fields(64, 8, extra_positive={"num_layers": 0})


class TestValidSplits:
    """VALID_SPLITS carries the canonical dataset split names."""

    def test_contains_canonical_splits(self) -> None:
        expected = frozenset({"train", "val", "test"})
        assert expected == VALID_SPLITS


class TestCoreExportsAndMasks:
    """Public core exports and strict-promotion mask coercion."""

    def test_core_exports_validators_and_mask_helper(self) -> None:
        assert diffav_core.validate_non_negative is validate_non_negative
        assert diffav_core.validate_positive_int is validate_positive_int
        assert "validate_non_negative" in diffav_core.__all__
        assert "validate_positive_int" in diffav_core.__all__
        assert "to_bool_mask" in diffav_core.__all__

    def test_to_bool_mask_strict_promotion_and_nan_safety(self) -> None:
        bool_mask = jnp.array([True, False, True])
        float_mask = jnp.array([1.0, 0.0, -0.0, -1.0, jnp.nan, -jnp.inf], dtype=jnp.float32)
        int_mask = jnp.array([2, 0, -1], dtype=jnp.int32)

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            out_bool = diffav_core.to_bool_mask(bool_mask)
            out_float = diffav_core.to_bool_mask(float_mask)
            out_int = diffav_core.to_bool_mask(int_mask)

        assert out_bool is bool_mask
        np.testing.assert_array_equal(
            np.asarray(out_float), np.array([True, False, False, False, False, False])
        )
        np.testing.assert_array_equal(np.asarray(out_int), np.array([True, False, False]))

        with pytest.raises(TypeError, match="complex"):
            diffav_core.to_bool_mask(jnp.array([1.0 + 0.0j]))
