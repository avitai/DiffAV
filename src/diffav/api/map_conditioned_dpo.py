"""Map-conditioned Diffusion-DPO: preference fine-tuning of the scene diffuser.

Extends Diffusion-DPO to the map-conditioned trajectory model. The preference
log-probabilities condition on the *structured* scene (fused tokens + per-agent
anchor) rather than a flat context, and are computed in each agent's local
frame — the diffuser's native target frame. A ``freeze_tokenizer`` toggle
controls the central ablation: whether the DPO gradient adapts only the
diffusion backbone (frozen map encoder, the Diffusion-DPO / Gen-Drive norm) or
flows end-to-end into the tokenizer as well (optimizing the raw-data→result
pipeline through the map encoder).

The DPO objective algebra is delegated to
:class:`artifex.generative_models.training.rl.DPOTrainer` via a pre-encoded
:class:`_MapConditionedELBOScorer` adapter so each scene's map is encoded once
per step while sharing the exact DPO/SimPO objective implementation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import optax
from artifex.generative_models.training.rl import (
    GeneratedSequenceBatch,
    LogProbScorer,
    PreferenceBatch,
)
from flax import nnx
from substrax.optim import create_optimizer, OptimizerConfig

from diffav.alignment.dpo_trainer import DPOAlignmentConfig, evaluate_dpo_preference_loss
from diffav.api.map_conditioned import MapConditionedTrajectoryModel
from diffav.core.training_utils import nan_safe_gradients
from diffav.evaluation.map_conditioned_evaluator import ValidationScene


@dataclass(frozen=True, slots=True, kw_only=True)
class _MapConditionedELBOScorer(LogProbScorer):
    """Pre-encoded map-conditioned ELBO scorer for :class:`artifex` ``DPOTrainer``.

    Encodes each scene's map once before scoring chosen and rejected trajectory
    sets, keeping single-pass map encoding while delegating the preference loss
    and SimPO margin algebra to ``DPOTrainer``.
    """

    model: MapConditionedTrajectoryModel
    anchors: jax.Array
    scene_tokens: jax.Array
    scene_token_valid: jax.Array
    scene_token_pose: jax.Array | None
    reference_pose: jax.Array
    scene_keys: jax.Array
    num_samples: int
    valid: jax.Array | None = None

    def sequence_log_probs(self, batch: GeneratedSequenceBatch) -> jax.Array:
        """Score scene-grouped trajectories ``(S, P, A, T, 4)`` into flat ``(S * P,)``."""
        trajectories = batch.sequences

        def per_scene(  # noqa: PLR0913
            anchor: jax.Array,
            tokens: jax.Array,
            token_valid: jax.Array,
            token_pose: jax.Array | None,
            pose: jax.Array,
            traj_set: jax.Array,
            scene_key: jax.Array,
            scene_valid: jax.Array | None,
        ) -> jax.Array:
            pair_keys = jax.vmap(lambda idx: jax.random.fold_in(scene_key, idx))(
                jnp.arange(traj_set.shape[0])
            )
            return jax.vmap(
                lambda traj, pair_key: self.model.log_prob_given_conditioning(
                    traj,
                    anchor,
                    tokens,
                    token_valid,
                    reference_pose=pose,
                    key=pair_key,
                    num_samples=self.num_samples,
                    valid_mask=scene_valid,
                    scene_token_pose=token_pose,
                )
            )(traj_set, pair_keys)

        in_axes = (
            0,
            0,
            0,
            None if self.scene_token_pose is None else 0,
            0,
            0,
            0,
            None if self.valid is None else 0,
        )
        scores = jax.vmap(per_scene, in_axes=in_axes)(
            self.anchors,
            self.scene_tokens,
            self.scene_token_valid,
            self.scene_token_pose,
            self.reference_pose,
            trajectories,
            self.scene_keys,
            self.valid,
        )
        return scores.reshape(-1)


def _build_map_elbo_scorer(  # noqa: PLR0913
    model: MapConditionedTrajectoryModel,
    scenes: Any,
    agent_rows: jax.Array,
    reference_pose: jax.Array,
    scene_keys: jax.Array,
    *,
    num_samples: int,
    freeze_tokenizer: bool,
    valid: jax.Array | None = None,
) -> _MapConditionedELBOScorer:
    """Encode each scene's map once and return a bound :class:`LogProbScorer`."""
    anchors, scene_tokens, scene_token_valid, scene_token_pose = jax.vmap(
        lambda scene, rows: model.encode_conditioning(
            scene, rows, freeze_tokenizer=freeze_tokenizer
        )
    )(scenes, agent_rows)
    return _MapConditionedELBOScorer(
        model=model,
        anchors=anchors,
        scene_tokens=scene_tokens,
        scene_token_valid=scene_token_valid,
        scene_token_pose=scene_token_pose,
        reference_pose=reference_pose,
        scene_keys=scene_keys,
        num_samples=num_samples,
        valid=valid,
    )


def _tokenizers_have_identical_state(
    policy_model: MapConditionedTrajectoryModel,
    reference_model: MapConditionedTrajectoryModel,
) -> bool:
    """Return True when policy and reference tokenizers hold identical GraphDef and state.

    Performs static GraphDef, PyTree structure, shape, and dtype checks on host,
    then folds all leaf equality checks into a single device boolean (at most one
    host synchronization rather than one per parameter leaf).
    """
    if nnx.graphdef(policy_model.tokenizer) != nnx.graphdef(reference_model.tokenizer):
        return False
    policy_state = nnx.state(policy_model.tokenizer)
    ref_state = nnx.state(reference_model.tokenizer)
    policy_leaves, policy_treedef = jax.tree_util.tree_flatten(policy_state)
    ref_leaves, ref_treedef = jax.tree_util.tree_flatten(ref_state)
    if policy_treedef != ref_treedef:
        return False
    if any(
        a.shape != b.shape or a.dtype != b.dtype
        for a, b in zip(policy_leaves, ref_leaves, strict=True)
    ):
        return False
    if not policy_leaves:
        return True
    all_equal = jnp.asarray(True)
    for a, b in zip(policy_leaves, ref_leaves, strict=True):
        all_equal = all_equal & jnp.array_equal(a, b)
    return bool(all_equal)


def map_conditioned_dpo_loss(  # noqa: PLR0913
    policy_model: MapConditionedTrajectoryModel,
    reference_model: MapConditionedTrajectoryModel | None,
    batch: Mapping[str, Any],
    key: jax.Array,
    *,
    config: DPOAlignmentConfig,
    num_samples: int,
    freeze_tokenizer: bool,
    share_frozen_tokenizer: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Map-conditioned Diffusion-DPO loss over a scene-grouped batch of pairs.

    Each scene's map is encoded once and shared across all of its preference
    pairs and both the chosen and rejected sets, under the policy (and, unless
    ``config.reference_free``, the frozen reference). Policy and reference share
    the estimator ``key`` so per-sample Monte Carlo noise cancels in the
    log-ratio.

    Args:
        policy_model: The map-conditioned policy being fine-tuned.
        reference_model: Frozen reference for the KL anchor; ``None`` only in
            ``config.reference_free`` mode.
        batch: Scene-grouped mapping with a leading scene axis ``S`` and a
            per-scene pair axis ``P``: ``"scene"`` (stacked raw scene dicts),
            ``"agent_rows"`` ``(S, A)``, ``"chosen"`` / ``"rejected"``
            ``(S, P, A, T, 4)`` in the shared frame, and ``"reference_pose"``
            ``(S, A, 3)``.
        key: JAX random key.
        config: DPO configuration (beta, reference_free, label smoothing, …).
        num_samples: Monte-Carlo timestep/noise draws per log-prob.
        freeze_tokenizer: Passed to the policy log-prob — freeze the map encoder
            (backbone-only DPO) or let gradients flow into it.
        share_frozen_tokenizer: When ``True`` alongside ``freeze_tokenizer=True``,
            reuse the policy's stop-gradient-ed scene encoding for the frozen
            reference instead of running the identical tokenizer twice.

    Returns:
        Tuple of ``(scalar_loss, aux)`` with the implicit-reward metrics.
    """
    scenes = batch["scene"]
    rows = batch["agent_rows"]
    chosen = batch["chosen"]
    rejected = batch["rejected"]
    pose = batch["reference_pose"]
    valid = batch.get("valid")

    num_scenes = chosen.shape[0]
    scene_keys = (
        key
        if key.ndim >= 1 and key.shape[0] == num_scenes
        else jax.vmap(lambda idx: jax.random.fold_in(key, idx))(jnp.arange(num_scenes))
    )
    policy_scorer = _build_map_elbo_scorer(
        policy_model,
        scenes,
        rows,
        pose,
        scene_keys,
        num_samples=num_samples,
        freeze_tokenizer=freeze_tokenizer,
        valid=valid,
    )
    ref_scorer: _MapConditionedELBOScorer | None = None
    if not config.reference_free:
        if reference_model is None:
            msg = "reference_model is required when reference_free=False"
            raise ValueError(msg)
        if freeze_tokenizer and share_frozen_tokenizer:
            ref_scorer = _MapConditionedELBOScorer(
                model=reference_model,
                anchors=policy_scorer.anchors,
                scene_tokens=policy_scorer.scene_tokens,
                scene_token_valid=policy_scorer.scene_token_valid,
                scene_token_pose=policy_scorer.scene_token_pose,
                reference_pose=pose,
                scene_keys=scene_keys,
                num_samples=num_samples,
                valid=valid,
            )
        else:
            ref_scorer = _build_map_elbo_scorer(
                reference_model,
                scenes,
                rows,
                pose,
                scene_keys,
                num_samples=num_samples,
                freeze_tokenizer=True,
                valid=valid,
            )

    pref_batch = PreferenceBatch(
        chosen=GeneratedSequenceBatch.from_sequences(chosen),
        rejected=GeneratedSequenceBatch.from_sequences(rejected),
    )
    return evaluate_dpo_preference_loss(
        policy_model,
        reference_model,
        pref_batch,
        config=config,
        policy_scorer=policy_scorer,
        reference_scorer=ref_scorer,
    )


def assemble_dpo_batch(
    entries: Sequence[tuple[ValidationScene, jax.Array, jax.Array]],
) -> dict[str, Any]:
    """Stack per-scene preference pairs into a scene-grouped DPO batch.

    Scenes stack along a leading axis ``S`` and their pairs along a per-scene axis
    ``P`` — the structure :func:`map_conditioned_dpo_loss` needs to encode each
    scene once and share that conditioning across its pairs. Every scene must
    contribute the same number of pairs so the pair axis is rectangular (the
    steering spine emits a fixed ``num_pairs`` per scene).

    Args:
        entries: One ``(scene, chosen, rejected)`` per source scene, with
            ``chosen`` / ``rejected`` shaped ``(num_pairs, num_agents,
            future_steps, 4)`` in the shared frame.

    Returns:
        A batch mapping: ``"scene"`` (raw scene dicts stacked to leading ``S``),
        ``"agent_rows"`` ``(S, A)``, ``"reference_pose"`` ``(S, A, 3)``, and
        ``"chosen"`` / ``"rejected"`` ``(S, P, A, T, 4)``.

    Raises:
        ValueError: If ``entries`` is empty or scenes contribute differing pair
            counts.
    """
    if not entries:
        msg = "assemble_dpo_batch requires at least one scene entry"
        raise ValueError(msg)

    num_pairs = entries[0][1].shape[0]
    if any(
        chosen.shape[0] != num_pairs or rejected.shape[0] != num_pairs
        for _, chosen, rejected in entries
    ):
        msg = "assemble_dpo_batch requires every scene to contribute the same number of pairs"
        raise ValueError(msg)

    scenes_only, chosens, rejecteds = zip(*entries, strict=True)
    scene_dicts = [dict(scene.scene) for scene in scenes_only]
    return {
        "scene": jax.tree.map(lambda *leaves: jnp.stack(leaves, axis=0), *scene_dicts),
        "agent_rows": jnp.stack(tuple(map(lambda s: jnp.asarray(s.agent_rows), scenes_only))),
        "reference_pose": jnp.stack(
            tuple(map(lambda s: jnp.asarray(s.reference_pose), scenes_only))
        ),
        "valid": jnp.stack(tuple(map(lambda s: jnp.asarray(s.valid), scenes_only))),
        "chosen": jnp.stack(chosens),
        "rejected": jnp.stack(rejecteds),
    }


def build_dpo_arm(
    model: MapConditionedTrajectoryModel,
    *,
    learning_rate: float = 1e-6,
    gradient_clip: float = 1.0,
) -> tuple[MapConditionedTrajectoryModel, MapConditionedTrajectoryModel, nnx.Optimizer[Any]]:
    """Clone the fine-tuning policy and frozen reference for one ablation arm.

    Both arms of the freeze-vs-learnable ablation share this construction; they
    differ only in the ``freeze_tokenizer`` flag passed to
    :func:`map_conditioned_dpo_step`. That flag stop-gradients the encoded scene
    (tokens *and* anchor) in the frozen arm, so the tokenizer receives exactly
    zero gradient and Adam leaves it untouched — the optimizer therefore
    optimizes ``nnx.Param`` in both arms and the freeze is carried entirely by
    the toggle (a single-variable ablation).

    Args:
        model: The base map-conditioned model to fine-tune (left untouched).
        learning_rate: Adam learning rate. Defaults to ``1e-6`` — the
            over-optimization-safe rate root-caused in the ablation; larger
            rates (the earlier ``1e-4``) drive the policy into reward hacking.
        gradient_clip: Global-norm gradient clip.

    Returns:
        Tuple of ``(policy, reference, optimizer)`` — ``policy`` and
        ``reference`` are independent clones; ``reference`` is the frozen KL
        anchor.
    """
    policy = nnx.clone(model, arrays=True)
    reference = nnx.clone(model, arrays=True)
    optimizer = create_optimizer(
        policy,
        OptimizerConfig(
            optimizer_type="adam",
            learning_rate=learning_rate,
            gradient_clip_norm=gradient_clip,
            max_consecutive_nonfinite=10,
        ),
    )
    return policy, reference, optimizer


@partial(
    nnx.jit,
    static_argnames=("config", "num_samples", "freeze_tokenizer", "share_frozen_tokenizer"),
)
def _chunk_value_and_grad(  # noqa: PLR0913
    policy_model: MapConditionedTrajectoryModel,
    reference_model: MapConditionedTrajectoryModel | None,
    sub_batch: Mapping[str, Any],
    key: jax.Array,
    *,
    config: DPOAlignmentConfig,
    num_samples: int,
    freeze_tokenizer: bool,
    share_frozen_tokenizer: bool = False,
) -> tuple[tuple[jax.Array, dict[str, jax.Array]], Any]:
    """Jitted (value, aux), gradient of the DPO loss over one scene chunk.

    Compiled once per chunk shape (and ``config`` / ``num_samples`` /
    ``freeze_tokenizer``) and reused across every chunk and optimizer step, which
    is the difference between a seconds-long and an hours-long accumulation run
    (the eager loop dispatches each op unfused for every scene of every step).
    The unweighted gradient is returned; the caller scales it by the chunk's pair
    share, so a ragged final chunk does not trigger a recompile.
    """

    def loss_fn(model: MapConditionedTrajectoryModel) -> tuple[jax.Array, dict[str, jax.Array]]:
        """DPO loss of the traced policy over this chunk."""
        return map_conditioned_dpo_loss(
            model,
            reference_model,
            sub_batch,
            key,
            config=config,
            num_samples=num_samples,
            freeze_tokenizer=freeze_tokenizer,
            share_frozen_tokenizer=share_frozen_tokenizer,
        )

    return nnx.value_and_grad(loss_fn, has_aux=True)(policy_model)


def _slice_scene_batch(batch: Mapping[str, Any], start: int, stop: int) -> dict[str, Any]:
    """Take scenes ``[start:stop]`` from a scene-grouped batch."""
    return {
        "scene": jax.tree.map(lambda leaf: leaf[start:stop], batch["scene"]),
        "agent_rows": batch["agent_rows"][start:stop],
        "reference_pose": batch["reference_pose"][start:stop],
        "chosen": batch["chosen"][start:stop],
        "rejected": batch["rejected"][start:stop],
    }


@nnx.jit(donate_argnames=("policy_model", "optimizer"))
def _apply_accumulated_dpo_update(
    policy_model: MapConditionedTrajectoryModel,
    optimizer: nnx.Optimizer[Any],
    total_loss: jax.Array,
    accumulated_grads: Any,
) -> tuple[jax.Array, jax.Array]:
    """Compute global gradient norm, guard NaNs, and apply one compiled optimizer update."""
    grad_norm = jnp.asarray(optax.tree.norm(accumulated_grads))
    safe_grads, has_nan = nan_safe_gradients(total_loss, accumulated_grads)
    optimizer.update(policy_model, safe_grads)
    return grad_norm, has_nan


def map_conditioned_dpo_step(  # noqa: PLR0913
    policy_model: MapConditionedTrajectoryModel,
    reference_model: MapConditionedTrajectoryModel | None,
    optimizer: nnx.Optimizer[Any],
    batch: Mapping[str, Any],
    key: jax.Array,
    *,
    config: DPOAlignmentConfig,
    num_samples: int,
    freeze_tokenizer: bool,
    scene_microbatch: int = 0,
    share_frozen_tokenizer: bool | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Apply one map-conditioned Diffusion-DPO update over a scene-grouped batch.

    Differentiates :func:`map_conditioned_dpo_loss` with respect to the policy,
    zeros the gradients on any NaN, and applies the optimizer update in place.
    The ``freeze_tokenizer`` flag is the ablation's single independent variable:
    ``True`` freezes the map encoder (backbone-only DPO), ``False`` lets the
    gradient flow end-to-end into the tokenizer.

    Peak training memory grows linearly with the number of scenes evaluated in a
    single backward pass. ``scene_microbatch`` splits the batch's scenes into
    chunks, differentiates each chunk separately, and accumulates the gradients —
    the standard Diffusion-DPO recipe (local batch of one, gradient accumulation
    to the effective batch). Each chunk's gradient is weighted by its share of the
    total pairs, so the accumulated update equals the full-batch update exactly,
    even when the final chunk is short (the mean-over-pairs DPO loss would
    otherwise over-weight a ragged chunk).

    Args:
        policy_model: The policy being fine-tuned (updated in place).
        reference_model: Frozen reference for the KL anchor; ``None`` only in
            ``config.reference_free`` mode.
        optimizer: NNX optimizer wrapping ``policy_model``.
        batch: Scene-grouped batch from :func:`assemble_dpo_batch`.
        key: JAX random key.
        config: DPO configuration.
        num_samples: Monte-Carlo timestep/noise draws per log-prob.
        freeze_tokenizer: Freeze the map encoder (frozen arm) or adapt it
            end-to-end (learnable arm).
        scene_microbatch: Scenes per backward pass; ``0`` (default) evaluates all
            scenes at once, matching the un-accumulated behavior.
        share_frozen_tokenizer: When ``True`` with ``freeze_tokenizer=True``,
            share the frozen tokenizer forward pass across policy and reference.
            Defaults to ``None``, which auto-enables sharing whenever
            ``freeze_tokenizer=True`` and policy/reference tokenizers hold
            identical state.

    Returns:
        Tuple of ``(loss, aux)`` with the implicit-reward metrics plus
        ``grad_norm`` and ``has_nan``. ``loss`` and the reward metrics equal the
        full-batch values regardless of ``scene_microbatch``.
    """
    num_scenes = int(batch["chosen"].shape[0])
    pairs_per_scene = int(batch["chosen"].shape[1])
    chunk = num_scenes if scene_microbatch <= 0 else min(scene_microbatch, num_scenes)
    total_pairs = num_scenes * pairs_per_scene

    resolved_share = (
        freeze_tokenizer
        and not config.reference_free
        and reference_model is not None
        and _tokenizers_have_identical_state(policy_model, reference_model)
        if share_frozen_tokenizer is None
        else share_frozen_tokenizer
    )

    all_scene_keys = jax.vmap(lambda idx: jax.random.fold_in(key, idx))(jnp.arange(num_scenes))
    total_loss = jnp.array(0.0)
    accumulated: Any = None
    aggregated: dict[str, jax.Array] = {}
    for start in range(0, num_scenes, chunk):
        stop = min(start + chunk, num_scenes)
        sub_batch = _slice_scene_batch(batch, start, stop)
        weight = ((stop - start) * pairs_per_scene) / total_pairs

        # The per-chunk value_and_grad is jitted (compiled once per chunk shape and
        # reused across chunks and steps — a >100x speedup over the eager loop),
        # while the pair-count weight is applied outside so a ragged final chunk
        # does not force a recompile. Slicing all_scene_keys[start:stop] keeps
        # per-scene/per-pair draws independent AND bit-identical across chunk sizes.
        (chunk_loss, aux), grads = _chunk_value_and_grad(
            policy_model,
            reference_model,
            sub_batch,
            all_scene_keys[start:stop],
            config=config,
            num_samples=num_samples,
            freeze_tokenizer=freeze_tokenizer,
            share_frozen_tokenizer=resolved_share,
        )
        total_loss = total_loss + chunk_loss * weight
        weighted_grads = jax.tree_util.tree_map(lambda g, w=weight: g * w, grads)
        accumulated = (
            weighted_grads
            if accumulated is None
            else jax.tree_util.tree_map(jnp.add, accumulated, weighted_grads)
        )
        for name, value in aux.items():
            aggregated[name] = aggregated.get(name, jnp.array(0.0)) + weight * value

    if accumulated is not None:
        grad_norm, has_nan = _apply_accumulated_dpo_update(
            policy_model, optimizer, total_loss, accumulated
        )
    else:
        grad_norm = jnp.array(0.0)
        has_nan = jnp.asarray(False)

    aggregated["grad_norm"] = grad_norm
    aggregated["has_nan"] = has_nan
    return total_loss, aggregated
