"""Tests for artifex DPO integration, strict-margin pairing, 8-class STL rewards,
physical adversarial search, flax.nnx.EMA, BEV continuity sign, and checkpoint StableHLO export."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import pytest
from artifex.generative_models.training.rl import DPOTrainer, GeneratedSequenceBatch
from flax import nnx
from substrax.testing.accuracy import assert_forward_error

from diffav.alignment.dpo_trainer import (
    create_reference_model,
    DiffusionELBOScorer,
    DPOAlignmentConfig,
    DPOAlignmentTrainer,
)
from diffav.alignment.rewards import compute_scenario_reward
from diffav.alignment.steering_spine import build_steering_pairs, CandidatePool
from diffav.api.config import MinerConfig
from diffav.api.map_conditioned import (
    MapConditionedTrajectoryConfig,
    MapConditionedTrajectoryModel,
)
from diffav.api.map_conditioned_trainer import MapConditionedTrainer, TrainingConfig
from diffav.api.scenario_miner import (
    _scene_to_context_array,  # pyright: ignore[reportPrivateUsage]
    create_scenario_miner,
)
from diffav.core.types import (
    AgentState,
    AgentType,
    ModalityMode,
    ScenarioType,
    SceneContext,
    TrajectoryPrediction,
)
from diffav.data.tokenizer import ModalityBudgetConfig, ModalitySelectionConfig, TokenizerConfig
from diffav.models.checkpointing import CheckpointConfig, DiffAVCheckpointManager
from diffav.models.trajectory_diffusion import (
    DiffusionScheduleConfig,
    TrajectoryDiffusionConfig,
    TrajectoryDiffusionModel,
)
from diffav.occupancy.flow_model import OccupancyFlowConfig, OccupancyGridPrediction
from diffav.occupancy.losses import FlowConsistencyLoss, FlowConsistencyLossConfig
from diffav.occupancy.rasterizer import RasterizerConfig, SceneRasterizer
from scripts.export_stablehlo import export_to_stablehlo


class TestAlignmentRewardsAndExport:
    """Artifex DPO scoring, strict margins, 8-class STL rewards, EMA, continuity, StableHLO."""

    def test_diffusion_elbo_scorer_binds_and_integrates_with_artifex_dpo_trainer(self) -> None:
        cfg = TrajectoryDiffusionConfig(
            hidden_dim=16,
            num_heads=2,
            num_blocks=1,
            num_temporal_layers=1,
            num_social_layers=1,
            future_steps=4,
            num_agents_max=2,
            context_dim=8,
            schedule=DiffusionScheduleConfig(num_timesteps=6),
        )
        policy = TrajectoryDiffusionModel(cfg, rngs=nnx.Rngs(params=jax.random.key(0)))
        ref = create_reference_model(policy)
        scorer = DiffusionELBOScorer(num_samples=2, eval_key=jax.random.key(7))
        bound = scorer.bind(policy)
        assert isinstance(bound, DiffusionELBOScorer)
        seq_batch = GeneratedSequenceBatch.from_sequences(
            jnp.zeros((2, 2, 4, 4), dtype=jnp.float32),
            conditioning={
                "scene_contexts": jnp.zeros((2, 2, 8), dtype=jnp.float32),
                "eval_key": jax.random.split(jax.random.key(11), 2),
            },
        )
        log_probs = bound.sequence_log_probs(seq_batch)
        assert log_probs.shape == (2,)
        assert bool(jnp.all(jnp.isfinite(log_probs)))
        assert bool(jnp.all(log_probs <= 0.0))

        trainer = DPOAlignmentTrainer(
            policy,
            nnx.Optimizer(policy, __import__("optax").adam(1e-3), wrt=nnx.Param),
            config=DPOAlignmentConfig(beta=10.0, num_log_prob_samples=2),
            reference_model=ref,
        )
        assert isinstance(trainer.artifex_trainer, DPOTrainer)

        # Shift policy weights away from ref so reference-based log-ratios are non-zero,
        # and verify compute_dpo_loss delegates through artifex_trainer with exact parity
        # against the closed-form DPO/SimPO objective in reference-based and reference-free modes.
        assert policy.backbone.output_proj.bias is not None
        policy.backbone.output_proj.bias[...] = jnp.array([0.4, -0.3, 0.2, -0.1], dtype=jnp.float32)
        batch = {
            "chosen": jnp.zeros((2, 2, 4, 4), dtype=jnp.float32),
            "rejected": jnp.ones((2, 2, 4, 4), dtype=jnp.float32) * 0.5,
            "scene_contexts": jnp.zeros((2, 2, 8), dtype=jnp.float32),
        }
        key = jax.random.key(13)
        for reference_free, simpo_gamma in ((False, 0.0), (True, 0.0), (True, 0.75)):
            dpo_cfg = DPOAlignmentConfig(
                beta=2.5,
                label_smoothing=0.05,
                reference_free=reference_free,
                simpo_gamma=simpo_gamma,
                num_log_prob_samples=2,
            )
            check_trainer = DPOAlignmentTrainer(
                policy,
                nnx.Optimizer(policy, __import__("optax").adam(1e-3), wrt=nnx.Param),
                config=dpo_cfg,
                reference_model=None if reference_free else ref,
            )
            called: list[bool] = []
            orig_create = check_trainer.artifex_trainer.create_loss_fn

            def spy_create(
                orig: Callable[[], Any] = orig_create,
                calls: list[bool] = called,
            ) -> Any:
                calls.append(True)
                return orig()

            check_trainer.artifex_trainer.create_loss_fn = spy_create  # type: ignore[method-assign]
            loss_art, aux_art = check_trainer.compute_dpo_loss(batch, key)
            assert called, "compute_dpo_loss bypassed artifex_trainer.create_loss_fn()"

            p_c = check_trainer.compute_trajectory_log_prob(
                policy, batch["chosen"], batch["scene_contexts"], key
            )
            p_r = check_trainer.compute_trajectory_log_prob(
                policy, batch["rejected"], batch["scene_contexts"], key
            )
            if reference_free:
                lr_c, lr_r = p_c, p_r
            else:
                lr_c = p_c - check_trainer.compute_trajectory_log_prob(
                    ref, batch["chosen"], batch["scene_contexts"], key
                )
                lr_r = p_r - check_trainer.compute_trajectory_log_prob(
                    ref, batch["rejected"], batch["scene_contexts"], key
                )
            logits = dpo_cfg.beta * (lr_c - lr_r) - (simpo_gamma if reference_free else 0.0)
            ls = dpo_cfg.label_smoothing
            loss_ref = jnp.mean(
                (1.0 - ls) * (-jax.nn.log_sigmoid(logits)) + ls * (-jax.nn.log_sigmoid(-logits))
            )
            margin_ref = jnp.mean(dpo_cfg.beta * (lr_c - lr_r))
            chosen_lr_ref = jnp.mean(lr_c)
            assert_forward_error(loss_art, loss_ref, condition=1.0, what="DPO loss parity")
            assert_forward_error(
                aux_art["reward_margin"],
                margin_ref,
                condition=1.0,
                what="DPO reward_margin parity",
            )
            assert_forward_error(
                aux_art["chosen_log_ratios"],
                chosen_lr_ref,
                condition=1.0,
                what="DPO chosen_log_ratios parity",
            )

    def test_build_steering_pairs_enforces_strict_positive_margins_and_drops_ties(self) -> None:
        # Tied pool under selection_pressure > 0 must return None rather than zero-margin pairs.
        tied_pool = CandidatePool(
            trajectories=jnp.zeros((4, 2, 4, 4)),
            rewards=jnp.array([1.0, 1.0, 1.0, 1.0]),
            feasible=jnp.ones((4,), dtype=bool),
            offroad_fraction=jnp.zeros((4,)),
        )
        assert (
            build_steering_pairs(
                tied_pool, selection_pressure=0.5, num_pairs=2, key=jax.random.key(0)
            )
            is None
        )

        # Distinct rewards emit strictly positive margins for every pair.
        ranked_pool = CandidatePool(
            trajectories=jnp.arange(4 * 2 * 4 * 4, dtype=jnp.float32).reshape(4, 2, 4, 4),
            rewards=jnp.array([0.1, 0.4, 0.4, 0.9]),
            feasible=jnp.ones((4,), dtype=bool),
            offroad_fraction=jnp.zeros((4,)),
        )
        paired = build_steering_pairs(
            ranked_pool, selection_pressure=0.3, num_pairs=3, key=jax.random.key(1)
        )
        assert paired is not None
        _, _, margins = paired
        assert bool(jnp.all(margins > 0.0))

    def test_all_eight_scenario_types_have_differentiable_nonconstant_stl_rewards(self) -> None:
        assert len(ScenarioType) == 8
        t_axis = jnp.linspace(0.0, 4.0, 12)
        base_traj = jnp.stack(
            [
                8.0 * t_axis,
                1.5 * jnp.sin(0.5 * t_axis),
                0.2 * t_axis,
                jnp.full_like(t_axis, 8.0),
            ],
            axis=-1,
        )[None, :, :]
        other_traj = base_traj.at[:, :, 1].add(4.0)
        trajectories = jnp.concatenate([base_traj, other_traj], axis=0)

        for scenario in ScenarioType:
            # Exact STL semantics are bounded and finite for every scenario type.
            exact_val = compute_scenario_reward(trajectories, scenario.value, reference_speed=10.0)
            assert -1.0 <= float(exact_val) <= 1.0
            assert bool(jnp.isfinite(exact_val))

            # Smooth softmax STL guidance is differentiable and non-constant across all 8 types.
            val, grad = jax.value_and_grad(
                lambda tr, sc=scenario.value: compute_scenario_reward(
                    tr, sc, reference_speed=10.0, approx_method="softmax"
                )
            )(trajectories)
            assert -1.0 <= float(val) <= 1.0
            assert bool(jnp.all(jnp.isfinite(grad)))
            assert float(jnp.max(jnp.abs(grad))) > 0.0, f"zero gradient for {scenario}"

    def test_adversarial_search_regenerates_predictions_from_exact_perturbed_context(self) -> None:
        miner = create_scenario_miner(
            MinerConfig(
                max_agents=2,
                prediction_horizon=6,
                context_dim=16,
                hidden_dim=16,
                num_blocks=1,
                num_temporal_layers=1,
                num_social_layers=1,
                num_heads=2,
                num_diffusion_steps=4,
            ),
            rngs=nnx.Rngs(params=jax.random.key(0)),
        )

        def vulnerable_planner(ctx: SceneContext) -> TrajectoryPrediction:
            # Planner copies first agent position with impossible speed jump -> high physics loss.
            pos0 = ctx.agent_states[0].position
            bad = jnp.zeros((1, 6, 4), dtype=jnp.float32)
            bad = bad.at[0, :, :2].set(pos0[None, :] + jnp.arange(6)[:, None] * 15.0)
            return TrajectoryPrediction(trajectories=bad, agent_ids=("ego",))

        cases = miner.adversarial_search(
            vulnerable_planner,
            budget=1,
            perturbation_steps=2,
            step_size=0.1,
            key=jax.random.key(5),
        )
        assert len(cases) == 1
        adv_ctx = cases[0].scenario.context
        re_encoded = _scene_to_context_array(adv_ctx, miner.config.context_dim)
        # Zero-padded tail beyond physical [x, y, vx, vy] must remain strictly zero,
        # and stored predictions must match sampling from adv_ctx directly!
        assert float(jnp.max(jnp.abs(re_encoded[:, 4:]))) == 0.0
        _, perturb_key = jax.random.split(jax.random.key(5))
        sample_key = jax.random.fold_in(perturb_key, 0)
        direct = miner.model.sample(re_encoded, key=sample_key)
        np.testing.assert_array_equal(
            np.asarray(cases[0].scenario.predictions.trajectories),
            np.asarray(direct.trajectories),
        )

    def test_map_conditioned_trainer_uses_flax_nnx_ema(self) -> None:
        tok = TokenizerConfig(
            embed_dim=16,
            num_heads=2,
            num_egnn_layers=1,
            budgets=ModalityBudgetConfig(max_polylines=4),
            modalities=ModalitySelectionConfig(lidar=ModalityMode.OFF, camera=ModalityMode.OFF),
        )
        diff = TrajectoryDiffusionConfig(
            hidden_dim=16,
            num_heads=2,
            num_blocks=1,
            num_temporal_layers=1,
            num_social_layers=1,
            future_steps=4,
            num_agents_max=4,
            context_dim=16,
            scene_token_dim=16,
            use_map_cross_attention=True,
            schedule=DiffusionScheduleConfig(num_timesteps=4),
        )
        model = MapConditionedTrajectoryModel(
            MapConditionedTrajectoryConfig(tokenizer=tok, diffusion=diff),
            rngs=nnx.Rngs(0),
        )
        trainer = MapConditionedTrainer(model, TrainingConfig(total_steps=10, warmup_steps=2))
        assert isinstance(trainer.ema, nnx.EMA)

    def test_bev_continuity_matches_rasterizer_chart_sign_and_rectangular_grid(self) -> None:
        cfg_default = OccupancyFlowConfig()
        assert cfg_default.grid_size_m == pytest.approx(80.0)
        cfg_rect = OccupancyFlowConfig(
            grid_resolution=(32, 16),
            modes_per_scale=(4, 2),
            num_layers_per_scale=(1, 1),
            hidden_channels=8,
            use_gradient_checkpointing=False,
        )
        assert cfg_rect.grid_shape == (32, 16)

        # Render a vehicle moving forward (+x at 4 m/s) in fixed initial ego frame.
        rast_cfg = RasterizerConfig(grid_resolution=32, grid_size_m=32.0)
        rast = SceneRasterizer(rast_cfg)
        frame_ego = AgentState(
            position=jnp.array([0.0, 0.0]),
            heading=0.0,
            velocity=4.0,
            acceleration=0.0,
            agent_type=AgentType.VEHICLE,
        )
        occ_frames = []
        for step in range(4):
            ego_t = AgentState(
                position=jnp.array([4.0 * 0.25 * step, 0.0]),
                heading=0.0,
                velocity=4.0,
                acceleration=0.0,
                agent_type=AgentType.VEHICLE,
            )
            scene = SceneContext(
                ego_state=ego_t,
                agent_states=(),
                map_features=(),
                timestamps=jnp.array([0.0]),
            )
            occ_frames.append(rast.rasterize(scene, frame_ego=frame_ego).occupancy)

        occ = jnp.transpose(jnp.stack(occ_frames), (0, 3, 1, 2))[None]  # (1, T, 3, H, W)
        forward_flow = jnp.zeros((1, 4, 32, 32, 2)).at[..., 0].set(4.0)
        reversed_flow = jnp.zeros((1, 4, 32, 32, 2)).at[..., 0].set(-4.0)

        loss_fn = FlowConsistencyLoss(
            FlowConsistencyLossConfig(dt=0.25, cell_size_m=rast_cfg.cell_size_m)
        )
        loss_fwd = loss_fn.compute(OccupancyGridPrediction(occupancy=occ, flow=forward_flow))
        loss_rev = loss_fn.compute(OccupancyGridPrediction(occupancy=occ, flow=reversed_flow))
        assert float(loss_fwd) < float(loss_rev)

    def test_checkpoint_loaded_stablehlo_export_roundtrips_trained_weights(
        self, tmp_path: Path
    ) -> None:
        ckpt_dir = tmp_path / "ckpt"
        cfg = TrajectoryDiffusionConfig(
            hidden_dim=16,
            num_heads=2,
            num_blocks=1,
            num_temporal_layers=1,
            num_social_layers=1,
            future_steps=4,
            num_agents_max=2,
            context_dim=16,
            schedule=DiffusionScheduleConfig(num_timesteps=4),
        )
        trained = TrajectoryDiffusionModel(cfg, rngs=nnx.Rngs(params=jax.random.key(42)))
        # Shift output_proj bias distinctly away from fresh zero/init weights.
        assert trained.backbone.output_proj.bias is not None
        trained.backbone.output_proj.bias[...] = jnp.array(
            [3.5, -2.5, 1.25, 0.75], dtype=jnp.float32
        )

        with DiffAVCheckpointManager(CheckpointConfig(checkpoint_dir=str(ckpt_dir))) as mgr:
            mgr.save(trained, step=1, loss=0.25)
        (ckpt_dir / "run_config.json").write_text(
            json.dumps(
                {
                    "model_family": "bare",
                    "hidden_dim": 16,
                    "num_heads": 2,
                    "num_blocks": 1,
                    "num_temporal_layers": 1,
                    "num_social_layers": 1,
                    "horizon": 4,
                    "max_agents": 2,
                    "context_dim": 16,
                    "diffusion_steps": 4,
                }
            ),
            encoding="utf-8",
        )

        out_dir = tmp_path / "export"
        mlir_path = export_to_stablehlo(
            out_dir,
            checkpoint_dir=ckpt_dir,
            surface="step",
        )
        assert mlir_path.exists() and mlir_path.stat().st_size > 0
        serial_path = out_dir / "diffav_scenario_miner.jax_export"
        assert serial_path.exists()

        restored = jax.export.deserialize(bytearray(serial_path.read_bytes()))
        x_in = jnp.ones((2, 4, 4), dtype=jnp.float32)
        t_in = jnp.array(1.0, dtype=jnp.float32)
        ctx_in = jnp.ones((2, 16), dtype=jnp.float32)
        exported_out = restored.call(x_in, t_in, ctx_in)

        trained.eval()
        direct_out = trained.predict_noise(x_in, t_in, ctx_in)
        fresh = TrajectoryDiffusionModel(cfg, rngs=nnx.Rngs(params=jax.random.key(0)))
        fresh.eval()
        fresh_out = fresh.predict_noise(x_in, t_in, ctx_in)

        assert_forward_error(
            exported_out,
            direct_out,
            condition=1.0,
            what="deserialized StableHLO vs trained checkpoint",
        )
        assert not jnp.allclose(exported_out, fresh_out)

    def test_exact_stl_scenario_reward_avoids_long_horizon_sign_inversion(self) -> None:
        # 80-step WOD horizon: logsumexp at tau=4 added log(80)/4 = 1.0955 bias,
        # flipping satisfied forward/lane_change trajectories negative.
        t_axis = jnp.arange(80, dtype=jnp.float32) * 0.1
        fwd = jnp.stack(
            [
                10.0 * t_axis,
                jnp.zeros_like(t_axis),
                jnp.zeros_like(t_axis),
                jnp.full_like(t_axis, 10.0),
            ],
            axis=-1,
        )[None]
        lc = jnp.stack(
            [
                10.0 * t_axis,
                3.5 * (t_axis / t_axis[-1]),
                jnp.zeros_like(t_axis),
                jnp.full_like(t_axis, 10.0),
            ],
            axis=-1,
        )[None]
        r_fwd = compute_scenario_reward(fwd, ScenarioType.FORWARD, reference_speed=10.0)
        r_lc = compute_scenario_reward(lc, ScenarioType.LANE_CHANGE, reference_speed=10.0)
        assert float(r_fwd) > 0.0
        assert float(r_lc) > 0.0
        # Softmax smooth guidance stays simplex-bounded inside [min, max] with finite grad.
        val_sm, grad_sm = jax.value_and_grad(
            lambda tr: compute_scenario_reward(
                tr, ScenarioType.FORWARD, reference_speed=10.0, approx_method="softmax"
            )
        )(fwd)
        assert float(val_sm) > 0.0
        assert bool(jnp.all(jnp.isfinite(grad_sm)))

    def test_dpo_elbo_respects_normalization_prediction_type_and_valid_mask(self) -> None:
        from diffav.core.types import PredictionType
        from diffav.models.trajectory_diffusion import StateNormalizationConfig

        trajs = jnp.array(
            [[[[120.0, -30.0, 0.5, 15.0]] * 4, [[10.0, 5.0, -0.2, 8.0]] * 4]],
            dtype=jnp.float32,
        )
        ctxs = jnp.ones((1, 2, 8), dtype=jnp.float32)
        key = jax.random.key(19)
        lps: dict[PredictionType, float] = {}
        last_model: TrajectoryDiffusionModel | None = None
        last_trainer: DPOAlignmentTrainer | None = None
        for pred_type in (PredictionType.EPSILON, PredictionType.X0, PredictionType.V):
            cfg = TrajectoryDiffusionConfig(
                hidden_dim=16,
                num_heads=2,
                num_blocks=1,
                num_temporal_layers=1,
                num_social_layers=1,
                future_steps=4,
                num_agents_max=2,
                context_dim=8,
                schedule=DiffusionScheduleConfig(num_timesteps=6, prediction_type=pred_type),
                state_normalizer=StateNormalizationConfig(
                    offsets=(0.0, 0.0, 0.0, 0.0),
                    scales=(150.0, 150.0, 30.0, 30.0),
                ),
            )
            model = TrajectoryDiffusionModel(cfg, rngs=nnx.Rngs(params=jax.random.key(0)))
            trainer = DPOAlignmentTrainer(
                model,
                nnx.Optimizer(model, __import__("optax").adam(1e-3), wrt=nnx.Param),
                config=DPOAlignmentConfig(reference_free=True, num_log_prob_samples=2),
            )
            lps[pred_type] = float(trainer.compute_trajectory_log_prob(model, trajs, ctxs, key)[0])
            last_model = model
            last_trainer = trainer
        assert lps[PredictionType.EPSILON] != pytest.approx(lps[PredictionType.X0], abs=1e-4)
        assert lps[PredictionType.EPSILON] != pytest.approx(lps[PredictionType.V], abs=1e-4)

        # Masked agent row must not change ELBO when valid_mask zeros slot 1.
        assert last_model is not None and last_trainer is not None
        valid_mask = jnp.array([[[1.0] * 4, [0.0] * 4]], dtype=jnp.float32)
        trajs_pert = trajs.at[0, 1].set(999.0)
        lp_a = last_trainer.compute_trajectory_log_prob(
            last_model, trajs, ctxs, key, valid_mask=valid_mask
        )
        lp_b = last_trainer.compute_trajectory_log_prob(
            last_model, trajs_pert, ctxs, key, valid_mask=valid_mask
        )
        assert_forward_error(lp_a, lp_b, condition=1.0, what="DPO ELBO valid_mask invariance")

    def test_map_conditioned_checkpoint_stablehlo_export_roundtrips(self, tmp_path: Path) -> None:
        from diffav.api.map_conditioned import (
            build_map_conditioned_model,
            MapConditionedBuildSpec,
        )

        ckpt_dir = tmp_path / "map_ckpt"
        spec = MapConditionedBuildSpec(
            max_agents=2,
            future_steps=4,
            diffusion_steps=4,
            hidden_dim=16,
            num_heads=2,
            num_blocks=1,
            num_temporal_layers=1,
            num_social_layers=1,
        )
        map_model = build_map_conditioned_model(spec, rngs=nnx.Rngs(params=jax.random.key(7)))
        assert map_model.diffusion.backbone.output_proj.bias is not None
        map_model.diffusion.backbone.output_proj.bias[...] = jnp.array(
            [-1.5, 2.25, 0.5, -0.75], dtype=jnp.float32
        )
        from diffav.core.constants import SCENE_BACKBONE_ARCHITECTURE_VERSION

        with DiffAVCheckpointManager(CheckpointConfig(checkpoint_dir=str(ckpt_dir))) as mgr:
            mgr.save(
                map_model,
                step=1,
                loss=0.5,
                architecture_version=SCENE_BACKBONE_ARCHITECTURE_VERSION,
            )
        (ckpt_dir / "run_config.json").write_text(
            json.dumps(
                {
                    "hidden_dim": "16",
                    "num_heads": "2",
                    "num_blocks": "1",
                    "num_temporal_layers": "1",
                    "num_social_layers": "1",
                    "max_agents": "2",
                    "future_steps": "4",
                    "diffusion_steps": "4",
                    "kinematic_weight": "0.0",
                    "collision_weight": "0.0",
                    "gradient_checkpointing": "False",
                }
            ),
            encoding="utf-8",
        )

        out_dir = tmp_path / "map_export"
        mlir_path = export_to_stablehlo(
            out_dir,
            checkpoint_dir=ckpt_dir,
            surface="step",
            model_type="auto",
        )
        assert mlir_path.exists() and mlir_path.stat().st_size > 0
        serial_path = out_dir / "diffav_scenario_miner.jax_export"
        restored = jax.export.deserialize(bytearray(serial_path.read_bytes()))
        map_model.eval()
        # Feed real SceneTokenizer output (token count determined dynamically by tokenizer)
        # plus its scene_token_valid mask into the symbolically exported StableHLO function.
        n_rg = 20
        raw_scene = {
            "state/all/x": jnp.ones((2, 91), dtype=jnp.float32),
            "state/all/y": jnp.zeros((2, 91), dtype=jnp.float32),
            "state/all/bbox_yaw": jnp.zeros((2, 91), dtype=jnp.float32),
            "state/all/velocity_x": jnp.ones((2, 91), dtype=jnp.float32),
            "state/all/velocity_y": jnp.zeros((2, 91), dtype=jnp.float32),
            "state/all/valid": jnp.ones((2, 91), dtype=jnp.int32),
            "state/is_sdc": jnp.array([1, 0], dtype=jnp.int32),
            "roadgraph_samples/xyz": jnp.ones((n_rg, 3), dtype=jnp.float32),
            "roadgraph_samples/dir": jnp.ones((n_rg, 3), dtype=jnp.float32),
            "roadgraph_samples/type": jnp.ones((n_rg, 1), dtype=jnp.int32),
            "roadgraph_samples/id": jnp.repeat(jnp.arange(4, dtype=jnp.int32), 5).reshape(-1, 1),
            "roadgraph_samples/valid": jnp.ones((n_rg, 1), dtype=jnp.int32),
        }
        anchor, real_tokens, real_valid, _real_pose = map_model.encode_conditioning(
            raw_scene, jnp.array([0, 1], dtype=jnp.int32)
        )
        assert real_tokens.shape[0] != spec.max_agents + 1
        x_in = jnp.ones((2, 4, 4), dtype=jnp.float32)
        t_in = jnp.array(1.0, dtype=jnp.float32)
        exported_out = restored.call(x_in, t_in, anchor, real_tokens, real_valid)
        direct_out = map_model.diffusion.predict_noise(
            x_in,
            t_in,
            anchor,
            scene_tokens=real_tokens,
            scene_token_valid=real_valid,
        )
        assert_forward_error(
            exported_out,
            direct_out,
            condition=1.0,
            what="map-conditioned StableHLO export vs real tokenizer conditioning",
        )
