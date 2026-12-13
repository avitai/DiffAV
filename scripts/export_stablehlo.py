#!/usr/bin/env python
"""Export a DiffAV trajectory diffusion model to StableHLO MLIR and serialized jax.export.

Supports exporting either a freshly initialized default model or trained weights
restored from a :class:`~diffav.models.checkpointing.DiffAVCheckpointManager`
directory (reading ``run_config.json`` when present).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Literal

import jax
import jax.export
import jax.numpy as jnp
from flax import nnx

from diffav.api.map_conditioned import load_map_conditioned_from_checkpoint
from diffav.core.constants import SCENE_BACKBONE_ARCHITECTURE_VERSION
from diffav.models.checkpointing import (
    CheckpointConfig,
    CheckpointCorruptError,
    DiffAVCheckpointManager,
)
from diffav.models.trajectory_diffusion import (
    DiffusionScheduleConfig,
    TrajectoryDiffusionConfig,
    TrajectoryDiffusionModel,
)


logger = logging.getLogger(__name__)

ExportSurface = Literal["step", "sample"]

_NUM_AGENTS = 8
_FUTURE_STEPS = 80
_STATE_DIM = 4
_CONTEXT_DIM = 128
_HIDDEN_DIM = 128
_NUM_BLOCKS = 2
_NUM_TEMPORAL_LAYERS = 2
_NUM_SOCIAL_LAYERS = 1
_NUM_HEADS = 4
_NUM_DIFFUSION_STEPS = 10

_DEFAULT_OUTPUT_DIR = "artifacts"
_ARTIFACT_FILENAME = "diffav_scenario_miner.mlir"
_SERIALIZED_FILENAME = "diffav_scenario_miner.jax_export"


def _build_parser() -> argparse.ArgumentParser:
    """Return the CLI argument parser for StableHLO export."""
    parser = argparse.ArgumentParser(
        description="Export TrajectoryDiffusionModel to StableHLO .mlir and .jax_export.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        default=_DEFAULT_OUTPUT_DIR,
        help="Directory to write exported artifacts into.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Optional checkpoint directory containing Orbax checkpoints and run_config.json.",
    )
    parser.add_argument(
        "--surface",
        choices=("step", "sample"),
        default="step",
        help="Model surface to export ('step' for predict_noise, 'sample' for full rollout).",
    )
    parser.add_argument(
        "--model-type",
        choices=("auto", "diffusion", "map_conditioned"),
        default="auto",
        help=(
            "Checkpoint model family ('auto' detects MapConditionedTrajectoryModel checkpoints "
            "from run_config.json when present)."
        ),
    )
    return parser


def _is_map_conditioned_run_config(checkpoint_dir: Path | None) -> bool:
    """Return True when ``run_config.json`` describes a map-conditioned training run."""
    if checkpoint_dir is None:
        return False
    cfg_path = checkpoint_dir / "run_config.json"
    if not cfg_path.exists():
        return False
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if raw.get("model_family") == "bare":
        return False
    if raw.get("model_family") == "map_conditioned":
        return True
    required_keys = ("kinematic_weight", "collision_weight", "future_steps", "diffusion_steps")
    return all(key in raw for key in required_keys)


def _config_from_checkpoint_dir(checkpoint_dir: Path | None) -> TrajectoryDiffusionConfig:
    """Build :class:`TrajectoryDiffusionConfig` from ``run_config.json`` or defaults."""
    raw: dict[str, Any] = {}
    if checkpoint_dir is not None:
        cfg_path = checkpoint_dir / "run_config.json"
        if cfg_path.exists():
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))

    num_timesteps = int(raw.get("num_timesteps", raw.get("diffusion_steps", _NUM_DIFFUSION_STEPS)))
    return TrajectoryDiffusionConfig(
        hidden_dim=int(raw.get("hidden_dim", _HIDDEN_DIM)),
        num_blocks=int(raw.get("num_blocks", _NUM_BLOCKS)),
        num_temporal_layers=int(raw.get("num_temporal_layers", _NUM_TEMPORAL_LAYERS)),
        num_social_layers=int(raw.get("num_social_layers", _NUM_SOCIAL_LAYERS)),
        num_heads=int(raw.get("num_heads", _NUM_HEADS)),
        num_agents_max=int(raw.get("num_agents_max", raw.get("max_agents", _NUM_AGENTS))),
        future_steps=int(raw.get("future_steps", raw.get("horizon", _FUTURE_STEPS))),
        state_dim=int(raw.get("state_dim", _STATE_DIM)),
        context_dim=int(raw.get("context_dim", _CONTEXT_DIM)),
        schedule=DiffusionScheduleConfig(num_timesteps=num_timesteps),
    )


def _build_or_restore_model(
    checkpoint_dir: Path | None,
    *,
    model_type: Literal["auto", "diffusion", "map_conditioned"] = "auto",
) -> TrajectoryDiffusionModel:
    """Construct a model and restore checkpoint parameters when ``checkpoint_dir`` is given."""
    use_map_conditioned = model_type == "map_conditioned" or (
        model_type == "auto" and _is_map_conditioned_run_config(checkpoint_dir)
    )
    if use_map_conditioned and checkpoint_dir is not None:
        map_model = load_map_conditioned_from_checkpoint(
            checkpoint_dir,
            rngs=nnx.Rngs(params=jax.random.key(0)),
        )
        map_model.eval()
        return map_model.diffusion

    config = _config_from_checkpoint_dir(checkpoint_dir)
    model = TrajectoryDiffusionModel(config, rngs=nnx.Rngs(params=jax.random.key(0)))
    if checkpoint_dir is not None:
        if not checkpoint_dir.exists():
            msg = f"Checkpoint directory does not exist: {checkpoint_dir}"
            raise FileNotFoundError(msg)
        with DiffAVCheckpointManager(CheckpointConfig(checkpoint_dir=str(checkpoint_dir))) as mgr:
            restored = mgr.restore_latest(model)
        if restored is None:
            msg = f"No checkpoint steps found in {checkpoint_dir}"
            raise FileNotFoundError(msg)
        if (
            restored.architecture_version is not None
            and restored.architecture_version != SCENE_BACKBONE_ARCHITECTURE_VERSION
        ):
            msg = (
                f"Checkpoint in {checkpoint_dir} has backbone architecture version "
                f"{restored.architecture_version}, expected {SCENE_BACKBONE_ARCHITECTURE_VERSION}"
            )
            raise CheckpointCorruptError(msg)
        logger.info("Restored checkpoint from %s (step=%d)", checkpoint_dir, restored.step)
    model.eval()
    return model


def _export_step_surface(model: TrajectoryDiffusionModel) -> jax.export.Exported:
    """Trace and export ``TrajectoryDiffusionModel.predict_noise``."""
    cfg = model.config
    graphdef, model_state = nnx.split(model)

    noisy_spec = jax.ShapeDtypeStruct(
        shape=(cfg.num_agents_max, cfg.future_steps, cfg.state_dim),
        dtype=jnp.float32,
    )
    t_spec = jax.ShapeDtypeStruct(shape=(), dtype=jnp.float32)
    ctx_spec = jax.ShapeDtypeStruct(
        shape=(cfg.num_agents_max, cfg.context_dim),
        dtype=jnp.float32,
    )
    if cfg.use_map_cross_attention:
        token_dim = cfg.hidden_dim if cfg.scene_token_dim is None else cfg.scene_token_dim
        (num_tokens,) = jax.export.symbolic_shape("num_tokens", constraints=("num_tokens >= 1",))

        def predict_noise_map_fn(
            noisy_traj: jax.Array,
            t: jax.Array,
            scene_context: jax.Array,
            scene_tokens: jax.Array,
            scene_token_valid: jax.Array,
        ) -> jax.Array:
            frozen = nnx.merge(graphdef, model_state)
            eval_model = nnx.view(
                frozen,
                deterministic=True,
                use_running_average=True,
                raise_if_not_found=False,
            )
            return eval_model.predict_noise(
                noisy_traj,
                t,
                scene_context,
                scene_tokens=scene_tokens,
                scene_token_valid=scene_token_valid,
            )

        tokens_spec = jax.ShapeDtypeStruct(shape=(num_tokens, token_dim), dtype=jnp.float32)
        valid_spec = jax.ShapeDtypeStruct(shape=(num_tokens,), dtype=jnp.bool_)
        return jax.export.export(
            jax.jit(predict_noise_map_fn),
            platforms=["cuda", "cpu"],
        )(noisy_spec, t_spec, ctx_spec, tokens_spec, valid_spec)

    def predict_noise_fn(
        noisy_traj: jax.Array,
        t: jax.Array,
        scene_context: jax.Array,
    ) -> jax.Array:
        frozen = nnx.merge(graphdef, model_state)
        eval_model = nnx.view(
            frozen,
            deterministic=True,
            use_running_average=True,
            raise_if_not_found=False,
        )
        return eval_model.predict_noise(noisy_traj, t, scene_context)

    return jax.export.export(
        jax.jit(predict_noise_fn),
        platforms=["cuda", "cpu"],
    )(noisy_spec, t_spec, ctx_spec)


def _export_sample_surface(model: TrajectoryDiffusionModel) -> jax.export.Exported:
    """Trace and export ``TrajectoryDiffusionModel.sample`` over raw uint32 seed words."""
    cfg = model.config
    graphdef, model_state = nnx.split(model)

    ctx_spec = jax.ShapeDtypeStruct(
        shape=(cfg.num_agents_max, cfg.context_dim),
        dtype=jnp.float32,
    )
    seed_spec = jax.ShapeDtypeStruct(shape=(), dtype=jnp.uint32)
    if cfg.use_map_cross_attention:
        token_dim = cfg.hidden_dim if cfg.scene_token_dim is None else cfg.scene_token_dim
        (num_tokens,) = jax.export.symbolic_shape("num_tokens", constraints=("num_tokens >= 1",))

        def sample_map_fn(
            scene_context: jax.Array,
            scene_tokens: jax.Array,
            scene_token_valid: jax.Array,
            seed: jax.Array,
        ) -> jax.Array:
            frozen = nnx.merge(graphdef, model_state)
            eval_model = nnx.view(
                frozen,
                deterministic=True,
                use_running_average=True,
                raise_if_not_found=False,
            )
            return eval_model.sample(
                scene_context,
                key=jax.random.key(seed),
                scene_tokens=scene_tokens,
                scene_token_valid=scene_token_valid,
            ).trajectories

        tokens_spec = jax.ShapeDtypeStruct(shape=(num_tokens, token_dim), dtype=jnp.float32)
        valid_spec = jax.ShapeDtypeStruct(shape=(num_tokens,), dtype=jnp.bool_)
        return jax.export.export(
            jax.jit(sample_map_fn),
            platforms=["cuda", "cpu"],
        )(ctx_spec, tokens_spec, valid_spec, seed_spec)

    def sample_fn(scene_context: jax.Array, seed: jax.Array) -> jax.Array:
        frozen = nnx.merge(graphdef, model_state)
        eval_model = nnx.view(
            frozen,
            deterministic=True,
            use_running_average=True,
            raise_if_not_found=False,
        )
        return eval_model.sample(scene_context, key=jax.random.key(seed)).trajectories

    return jax.export.export(
        jax.jit(sample_fn),
        platforms=["cuda", "cpu"],
    )(ctx_spec, seed_spec)


def export_to_stablehlo(
    output_dir: Path,
    *,
    checkpoint_dir: Path | None = None,
    surface: ExportSurface = "step",
    model_type: Literal["auto", "diffusion", "map_conditioned"] = "auto",
) -> Path:
    """Export ``TrajectoryDiffusionModel`` to StableHLO ``.mlir`` and ``.jax_export``.

    Args:
        output_dir: Destination directory for exported artifacts.
        checkpoint_dir: Optional checkpoint directory to restore trained weights from.
        surface: ``"step"`` (``predict_noise``) or ``"sample"`` (reverse-diffusion rollout).
        model_type: ``"auto"``, ``"diffusion"``, or ``"map_conditioned"``.

    Returns:
        Resolved path to the written ``.mlir`` artifact.
    """
    if surface not in ("step", "sample"):
        msg = f"surface must be 'step' or 'sample', got {surface!r}"
        raise ValueError(msg)

    model = _build_or_restore_model(checkpoint_dir, model_type=model_type)
    exported = _export_step_surface(model) if surface == "step" else _export_sample_surface(model)

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / _ARTIFACT_FILENAME
    artifact_path.write_text(exported.mlir_module(), encoding="utf-8")

    serialized_path = output_dir / _SERIALIZED_FILENAME
    serialized_path.write_bytes(bytes(exported.serialize()))
    return artifact_path.resolve()


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for StableHLO export."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    parser = _build_parser()
    args = parser.parse_args(argv)
    ckpt_dir = None if args.checkpoint_dir is None else Path(args.checkpoint_dir)
    artifact_path = export_to_stablehlo(
        Path(args.output_dir),
        checkpoint_dir=ckpt_dir,
        surface=args.surface,
        model_type=args.model_type,
    )
    print(f"StableHLO export written to: {artifact_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
