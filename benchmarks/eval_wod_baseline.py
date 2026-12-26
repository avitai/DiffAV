#!/usr/bin/env python
"""Reproducible held-out WOD evaluation for a map-conditioned world model.

Evaluates a saved ``MapConditionedTrajectoryModel`` checkpoint on streamed
Waymo Open Dataset Motion validation scenes and records every metric quoted in
the repository's Status & Results summary:

- **Clustered ``minADE_K``**: oversample ``num_rollouts`` rollouts per scene,
  reduce to ``num_modes`` representative modes, and score ``tracks_to_predict``
  at 2 Hz alongside off-road rate and bicycle kinematic residual.
- **Best-of-N ``minADE``**: unclustered best-of-``best_of_k_rollouts`` oracle
  displacement error measuring dispersion vs. under-fitting.
- **Map-conditioning ablation**: re-evaluate the identical validation scenes
  with roadgraph tokens zeroed (:func:`~diffav.api.adversarial_metrics.map_zeroed_scene`)
  to quantify how much predictions rely on the map.
- **WOSAC realism**: mean normalized 10-feature WOSAC metametric over unguided
  rollouts against the logged scenarios.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import jax
import numpy as np
from dotenv import load_dotenv
from flax import nnx

from diffav.api.adversarial_metrics import map_zeroed_scene, rollout_realism
from diffav.api.map_conditioned import (
    load_map_conditioned_from_checkpoint,
    MapConditionedTrajectoryModel,
)
from diffav.api.map_conditioned_steering import sample_scene_candidates
from diffav.api.wod_validation import stream_validation_scenes
from diffav.core.constants import WOD_CURRENT_TIME_INDEX
from diffav.data.operators import AgentNormalizationConfig, AgentNormalizationOperator
from diffav.evaluation.map_conditioned_evaluator import (
    MapConditionedEvaluator,
    ValidationEvalConfig,
    ValidationScene,
)


logger = logging.getLogger("eval_wod_baseline")


@dataclass(frozen=True, slots=True, kw_only=True)
class BaselineEvalConfig:
    """Configuration for the held-out WOD baseline evaluation.

    Attributes:
        checkpoint_dir: Directory containing ``run_config.json`` and checkpoints.
        num_scenes: Held-out validation scenes to stream and score.
        num_rollouts: Rollouts per scene for oversample-and-cluster ``minADE_K``.
        num_modes: Representative modes clustered from ``num_rollouts``.
        best_of_k_rollouts: Optional unclustered rollout count for best-of-N
            dispersion measurement (``0`` disables the extra pass).
        realism_rollouts: Rollouts per scene for the WOSAC realism metametric.
        offroad_chunk_size: Polyline-chunk size bounding road-edge memory.
        num_sampling_steps: Optional strided DDIM step count (``None`` = DDPM).
        ddim_eta: DDIM stochasticity in ``[0, 1]`` (``0.0`` = deterministic ODE).
        max_agents: Agent slots per scene (must match the checkpoint).
        future_steps: Predicted horizon (must match the checkpoint).
        seed: Base random seed.
    """

    checkpoint_dir: str
    num_scenes: int = 32
    num_rollouts: int = 32
    num_modes: int = 6
    best_of_k_rollouts: int = 64
    realism_rollouts: int = 32
    offroad_chunk_size: int = 8
    num_sampling_steps: int | None = None
    ddim_eta: float = 0.0
    max_agents: int = 32
    future_steps: int = 80
    seed: int = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class BaselineEvalResult:
    """Aggregated held-out baseline metrics across validation scenes.

    Attributes:
        min_ade_clustered: Clustered ``minADE_K`` over ``tracks_to_predict`` (m).
        min_fde_clustered: Clustered ``minFDE_K`` over ``tracks_to_predict`` (m).
        miss_rate_clustered: Clustered 2.0 m miss rate over ``tracks_to_predict``.
        offroad_rate: Mean off-road rate over all valid agents in ``[0, 1]``.
        kinematic_residual: Mean bicycle kinematic residual.
        best_of_k_min_ade: Unclustered best-of-N ``minADE`` (m), or ``nan`` if
            disabled.
        map_zeroed_min_ade: Clustered ``minADE_K`` with all roadgraph tokens
            zeroed (m).
        map_degradation_ratio: ``map_zeroed_min_ade / min_ade_clustered``.
        realism: Mean normalized 10-feature WOSAC metametric in ``[0, 1]``.
        num_scenes: Number of validation scenes evaluated.
        num_rollouts: Rollouts sampled for clustered ``minADE_K``.
        num_modes: Modes clustered for ``minADE_K``.
        best_of_k_rollouts: Rollout count for ``best_of_k_min_ade``.
        num_sampling_steps: Strided DDIM steps used (``0`` indicates full DDPM).
    """

    min_ade_clustered: float
    min_fde_clustered: float
    miss_rate_clustered: float
    offroad_rate: float
    kinematic_residual: float
    best_of_k_min_ade: float
    map_zeroed_min_ade: float
    map_degradation_ratio: float
    realism: float
    num_scenes: int
    num_rollouts: int
    num_modes: int
    best_of_k_rollouts: int
    num_sampling_steps: int


def run_baseline_eval_on_scenes(
    model: MapConditionedTrajectoryModel,
    scenes: list[ValidationScene],
    config: BaselineEvalConfig,
    *,
    key: jax.Array,
) -> BaselineEvalResult:
    """Evaluate a map-conditioned model over pre-loaded validation scenes.

    Args:
        model: Restored or constructed map-conditioned model.
        scenes: Pre-loaded held-out validation scenes.
        config: Evaluation configuration.
        key: Base JAX random key.

    Returns:
        Aggregated :class:`BaselineEvalResult`.

    Raises:
        ValueError: If ``scenes`` is empty.
    """
    if not scenes:
        msg = "run_baseline_eval_on_scenes requires at least one validation scene"
        raise ValueError(msg)

    clustered_key, best_k_key, realism_key = jax.random.split(key, 3)
    clustered_eval = MapConditionedEvaluator(
        ValidationEvalConfig(
            num_rollouts=config.num_rollouts,
            num_modes=config.num_modes,
            offroad_chunk_size=config.offroad_chunk_size,
            num_sampling_steps=config.num_sampling_steps,
            ddim_eta=config.ddim_eta,
        )
    )
    normal = clustered_eval.evaluate(model, scenes, key=clustered_key)
    zeroed = clustered_eval.evaluate(
        model, [map_zeroed_scene(scene) for scene in scenes], key=clustered_key
    )

    if config.best_of_k_rollouts > 0:
        best_k_eval = MapConditionedEvaluator(
            ValidationEvalConfig(
                num_rollouts=config.best_of_k_rollouts,
                num_modes=None,
                offroad_chunk_size=config.offroad_chunk_size,
                num_sampling_steps=config.num_sampling_steps,
                ddim_eta=config.ddim_eta,
            )
        )
        best_of_k_min_ade = best_k_eval.evaluate(model, scenes, key=best_k_key).min_ade
    else:
        best_of_k_min_ade = float("nan")

    realism_scores = [
        rollout_realism(
            sample_scene_candidates(
                model,
                scene,
                num_candidates=config.realism_rollouts,
                key=jax.random.fold_in(realism_key, idx),
                num_sampling_steps=config.num_sampling_steps,
                ddim_eta=config.ddim_eta,
            ),
            scene,
            offroad_chunk_size=config.offroad_chunk_size,
        )
        for idx, scene in enumerate(scenes)
    ]

    degradation_ratio = zeroed.min_ade / max(normal.min_ade, 1e-9)
    return BaselineEvalResult(
        min_ade_clustered=normal.min_ade,
        min_fde_clustered=normal.min_fde,
        miss_rate_clustered=normal.miss_rate,
        offroad_rate=normal.offroad_rate,
        kinematic_residual=normal.kinematic_residual,
        best_of_k_min_ade=best_of_k_min_ade,
        map_zeroed_min_ade=zeroed.min_ade,
        map_degradation_ratio=degradation_ratio,
        realism=float(np.mean(realism_scores)),
        num_scenes=normal.num_scenes,
        num_rollouts=config.num_rollouts,
        num_modes=config.num_modes,
        best_of_k_rollouts=config.best_of_k_rollouts,
        num_sampling_steps=config.num_sampling_steps or 0,
    )


def write_baseline_report(result: BaselineEvalResult, output_dir: Path) -> Path:
    """Write ``eval_wod_baseline.csv`` and ``eval_wod_baseline.json`` under ``output_dir``.

    Args:
        result: Evaluation metrics to persist.
        output_dir: Destination directory (created if missing).

    Returns:
        Path to the written CSV file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = asdict(result)
    csv_path = output_dir / "eval_wod_baseline.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(payload.keys()))
        writer.writeheader()
        writer.writerow(payload)
    json_path = output_dir / "eval_wod_baseline.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return csv_path


def run_baseline_eval(config: BaselineEvalConfig, output_dir: Path) -> BaselineEvalResult:
    """Load a v4 checkpoint, stream WOD validation scenes, and write provenance reports.

    Args:
        config: Evaluation configuration.
        output_dir: Destination directory for CSV and JSON reports.

    Returns:
        Aggregated :class:`BaselineEvalResult`.

    Raises:
        RuntimeError: If no validation scenes could be streamed.
    """
    load_dotenv(".env.data")
    model = load_map_conditioned_from_checkpoint(config.checkpoint_dir, rngs=nnx.Rngs(config.seed))
    norm = AgentNormalizationOperator(
        AgentNormalizationConfig(current_step_idx=WOD_CURRENT_TIME_INDEX), rngs=nnx.Rngs(0)
    )
    scenes = stream_validation_scenes(
        norm,
        num_scenes=config.num_scenes,
        max_agents=config.max_agents,
        future_steps=config.future_steps,
    )
    if not scenes:
        msg = "No validation scenes streamed; check the WOD data path."
        raise RuntimeError(msg)
    result = run_baseline_eval_on_scenes(model, scenes, config, key=jax.random.key(config.seed))
    csv_path = write_baseline_report(result, output_dir)
    logger.info("Wrote baseline report to %s", csv_path)
    logger.info(
        "minADE_%d=%.3f m | minFDE_%d=%.3f m | MR=%.3f | best-of-%d=%.3f m | "
        "map_zeroed=%.3f m (%.2fx) | offroad=%.3f | kinematic=%.4f | realism=%.3f | scenes=%d",
        result.num_modes,
        result.min_ade_clustered,
        result.num_modes,
        result.min_fde_clustered,
        result.miss_rate_clustered,
        result.best_of_k_rollouts,
        result.best_of_k_min_ade,
        result.map_zeroed_min_ade,
        result.map_degradation_ratio,
        result.offroad_rate,
        result.kinematic_residual,
        result.realism,
        result.num_scenes,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for held-out WOD baseline evaluation."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    parser = argparse.ArgumentParser(description="Held-out WOD baseline evaluation.")
    parser.add_argument("--checkpoint-dir", default="checkpoints/wod-physics-v4")
    parser.add_argument("--num-scenes", type=int, default=32)
    parser.add_argument("--num-rollouts", type=int, default=32)
    parser.add_argument("--num-modes", type=int, default=6)
    parser.add_argument("--best-of-k", type=int, default=64)
    parser.add_argument("--realism-rollouts", type=int, default=32)
    parser.add_argument("--offroad-chunk-size", type=int, default=8)
    parser.add_argument("--sampling-steps", type=int, default=None)
    parser.add_argument("--ddim-eta", type=float, default=0.0)
    parser.add_argument("--max-agents", type=int, default=32)
    parser.add_argument("--future-steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="temp/baseline")
    args = parser.parse_args(argv)

    config = BaselineEvalConfig(
        checkpoint_dir=args.checkpoint_dir,
        num_scenes=args.num_scenes,
        num_rollouts=args.num_rollouts,
        num_modes=args.num_modes,
        best_of_k_rollouts=args.best_of_k,
        realism_rollouts=args.realism_rollouts,
        offroad_chunk_size=args.offroad_chunk_size,
        num_sampling_steps=args.sampling_steps,
        ddim_eta=args.ddim_eta,
        max_agents=args.max_agents,
        future_steps=args.future_steps,
        seed=args.seed,
    )
    run_baseline_eval(config, Path(args.output_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
