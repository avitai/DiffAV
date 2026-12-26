"""NNX source rules, premise checks, runtime conformance, and tree-mode tests."""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from substrax.testing import nnx_conformance, nnx_premises, nnx_rules, run_python, source_scans

import diffav
from diffav.core.se2_attention import SE2PairBiasAttention, SE2PairBiasAttentionConfig
from diffav.data.encoders.map import (
    _GlobalPolylineBlock,  # pyright: ignore[reportPrivateUsage]
)
from diffav.models.factorized_backbone import (
    _AdaLNAttentionSublayer,  # pyright: ignore[reportPrivateUsage]
    _FactorizedBlock,  # pyright: ignore[reportPrivateUsage]
    _MapCrossAttentionSublayer,  # pyright: ignore[reportPrivateUsage]
    FactorizedSceneBackbone,
    FactorizedSceneBackboneConfig,
)
from diffav.models.trajectory_diffusion import (
    DiffusionScheduleConfig,
    TrajectoryDiffusionConfig,
    TrajectoryDiffusionModel,
)
from diffav.models.trajectory_flow import (
    _BatchedSceneVelocityAdapter,  # pyright: ignore[reportPrivateUsage]
    FlowScheduleConfig,
    TrajectoryFlowConfig,
    TrajectoryFlowModel,
)
from diffav.occupancy.flow_model import (
    OccupancyFlowConfig,
    OccupancyFlowModel,
    OccupancyGrid,
)
from diffav.sensor.nerf_renderer import CameraPose, NeRFRenderer, NeRFRendererConfig


REPO_ROOT = Path(__file__).resolve().parents[2]

_BACKBONE_CONFIG = FactorizedSceneBackboneConfig(
    hidden_dim=8,
    num_heads=2,
    num_blocks=1,
    mlp_ratio=2.0,
    dropout_rate=0.2,
    future_steps=3,
    num_agents_max=2,
    state_dim=4,
    context_dim=8,
    use_map_cross_attention=True,
    scene_token_dim=8,
)

# Classes backed by datarax 0.1.17 OperatorModule / CompositeOperatorModule /
# DataSourceModule hold ``self._statistics = nnx.Variable(None)`` (a Python None
# in an nnx.Variable) or host record buffers on their datarax base class.
EXEMPT: dict[str, str] = {
    "diffav.api.map_conditioned.MapConditionedTrajectoryModel": (
        "Embeds SceneTokenizer (datarax CompositeOperatorModule holding _statistics=None)"
    ),
    "diffav.data.encoders.agent.AgentEncoder": "Subclasses datarax OperatorModule",
    "diffav.data.encoders.camera.CameraEncoder": "Subclasses datarax OperatorModule",
    "diffav.data.encoders.ego.EgoEncoder": "Subclasses datarax OperatorModule",
    "diffav.data.encoders.fusion.SceneFusionOperator": "Subclasses datarax CrossModalOperator",
    "diffav.data.encoders.lidar.LiDAREncoder": "Subclasses datarax OperatorModule",
    "diffav.data.encoders.map.MapEncoder": "Subclasses datarax OperatorModule",
    "diffav.data.encoders.traffic_light.TrafficLightEncoder": "Subclasses datarax OperatorModule",
    "diffav.data.operators.AgentNormalizationOperator": "Subclasses datarax OperatorModule",
    "diffav.data.operators.MapCroppingOperator": "Subclasses datarax OperatorModule",
    "diffav.data.operators.TemporalStackingOperator": "Subclasses datarax OperatorModule",
    "diffav.data.tokenizer.SceneTokenizer": "Subclasses datarax CompositeOperatorModule",
    "diffav.data.wod_source.WODSource": "Subclasses datarax DataSourceModule",
    "diffav.sensor.weather.FogAugmentation": "Subclasses datarax ModalityOperator",
    "diffav.sensor.weather.GlareAugmentation": "Subclasses datarax ModalityOperator",
    "diffav.sensor.weather.RainAugmentation": "Subclasses datarax ModalityOperator",
}


def _open_adaln_gates(block: _FactorizedBlock, rngs: nnx.Rngs) -> _FactorizedBlock:
    """Open DiT adaLN-Zero residual gates so sublayer dropout and gradients are active."""
    bias = block.adaln.proj.bias
    assert bias is not None
    bias[...] = jax.random.normal(rngs.params(), bias.shape, dtype=bias[...].dtype)
    return block


def _build_backbone(rngs: nnx.Rngs) -> FactorizedSceneBackbone:
    backbone = FactorizedSceneBackbone(_BACKBONE_CONFIG, rngs=rngs)
    _open_adaln_gates(backbone.blocks, rngs)
    out_bias = backbone.output_adaln.proj.bias
    assert out_bias is not None
    out_bias[...] = jax.random.normal(rngs.params(), out_bias.shape, dtype=out_bias[...].dtype)
    return backbone


def _build_diffusion(rngs: nnx.Rngs) -> TrajectoryDiffusionModel:
    model = TrajectoryDiffusionModel(
        TrajectoryDiffusionConfig(
            hidden_dim=8,
            num_heads=2,
            num_blocks=1,
            mlp_ratio=2.0,
            dropout_rate=0.2,
            future_steps=3,
            num_agents_max=2,
            state_dim=4,
            context_dim=8,
            schedule=DiffusionScheduleConfig(num_timesteps=8),
        ),
        rngs=rngs,
    )
    _open_adaln_gates(model.backbone.blocks, rngs)
    out_bias = model.backbone.output_adaln.proj.bias
    assert out_bias is not None
    out_bias[...] = jax.random.normal(rngs.params(), out_bias.shape, dtype=out_bias[...].dtype)
    return model


def _build_flow(rngs: nnx.Rngs) -> TrajectoryFlowModel:
    model = TrajectoryFlowModel(
        TrajectoryFlowConfig(
            hidden_dim=8,
            num_heads=2,
            num_blocks=1,
            mlp_ratio=2.0,
            dropout_rate=0.2,
            future_steps=3,
            num_agents_max=2,
            state_dim=4,
            context_dim=8,
            schedule=FlowScheduleConfig(num_steps=4),
        ),
        rngs=rngs,
    )
    _open_adaln_gates(model.backbone.blocks, rngs)
    out_bias = model.backbone.output_adaln.proj.bias
    assert out_bias is not None
    out_bias[...] = jax.random.normal(rngs.params(), out_bias.shape, dtype=out_bias[...].dtype)
    return model


def _build_global_polyline_block(rngs: nnx.Rngs) -> _GlobalPolylineBlock:
    block = _GlobalPolylineBlock(embed_dim=8, num_heads=2, cutoff=50.0, dropout_rate=0.2, rngs=rngs)
    # Open the zero-initialized residual output projection so dropout and gradients are active.
    kernel = block.attn.attn.out.kernel
    kernel[...] = 0.5 * jax.random.normal(rngs.params(), kernel.shape, dtype=kernel[...].dtype)
    return block


def _conformance_cases() -> dict[str, nnx_conformance.Case]:
    return {
        "diffav.core.se2_attention.SE2PairBiasAttention": nnx_conformance.Case(
            build=lambda rngs: SE2PairBiasAttention(
                SE2PairBiasAttentionConfig(
                    embed_dim=8,
                    num_heads=2,
                    num_rbf=4,
                    cutoff=50.0,
                    dropout_rate=0.2,
                    use_output_gate=True,
                    zero_init_output=False,
                ),
                rngs=rngs,
            ),
            inputs=lambda key: (
                jax.random.normal(key, (2, 4, 8)),
                jax.random.normal(jax.random.fold_in(key, 1), (2, 4, 3)),
            ),
            call=lambda mod, x, pose, rngs=None: jnp.stack(
                [mod(x[i : i + 1], query_pose=pose[i], rngs=rngs)[0] for i in range(x.shape[0])]
            ),
            has_dropout=True,
            rng_streams=("dropout",),
        ),
        "diffav.data.encoders.map._GlobalPolylineBlock": nnx_conformance.Case(
            build=_build_global_polyline_block,
            inputs=lambda key: (
                jax.random.normal(key, (2, 4, 8)),
                jax.random.normal(jax.random.fold_in(key, 1), (2, 4, 3)),
            ),
            call=lambda mod, x, pose, rngs=None: jnp.stack(
                [
                    mod(x[i], pose[i], jnp.ones((1, 1, 4, 4), dtype=bool), rngs=rngs)
                    for i in range(x.shape[0])
                ]
            ),
            has_dropout=True,
            rng_streams=("dropout",),
        ),
        "diffav.models.factorized_backbone._AdaLNAttentionSublayer": nnx_conformance.Case(
            build=lambda rngs: _AdaLNAttentionSublayer(
                8,
                num_heads=2,
                dropout_rate=0.2,
                rngs=rngs,
            ),
            inputs=lambda key: (
                jax.random.normal(key, (2, 3, 8)),
                jax.random.normal(jax.random.fold_in(key, 1), (2, 1, 8)),
                jax.random.normal(jax.random.fold_in(key, 2), (2, 1, 8)),
                jax.random.normal(jax.random.fold_in(key, 3), (2, 1, 8)),
            ),
            call=lambda mod, x, sh, sc, gt, rngs=None: mod(
                x,
                sh,
                sc,
                gt,
                mask=None,
                rngs=rngs,
            ),
            has_dropout=True,
            rng_streams=("dropout",),
        ),
        "diffav.models.factorized_backbone._MapCrossAttentionSublayer": nnx_conformance.Case(
            build=lambda rngs: _MapCrossAttentionSublayer(
                8,
                scene_token_dim=8,
                num_heads=2,
                dropout_rate=0.2,
                rngs=rngs,
            ),
            inputs=lambda key: (
                jax.random.normal(key, (2, 2, 3, 8)),
                jax.random.normal(jax.random.fold_in(key, 1), (2, 2, 1, 8)),
                jax.random.normal(jax.random.fold_in(key, 2), (2, 2, 1, 8)),
                jax.random.normal(jax.random.fold_in(key, 3), (2, 2, 1, 8)),
                jax.random.normal(jax.random.fold_in(key, 4), (2, 4, 8)),
            ),
            call=lambda mod, x, sh, sc, gt, st, rngs=None: jnp.stack(
                [
                    mod(x[i], sh[i], sc[i], gt[i], st[i], mask=None, rngs=rngs)
                    for i in range(x.shape[0])
                ]
            ),
            has_dropout=True,
            rng_streams=("dropout",),
        ),
        "diffav.models.factorized_backbone._FactorizedBlock": nnx_conformance.Case(
            build=lambda rngs: _open_adaln_gates(
                _FactorizedBlock(_BACKBONE_CONFIG, rngs=rngs),
                rngs,
            ),
            inputs=lambda key: (
                jax.random.normal(key, (2, 2, 3, 8)),
                jax.random.normal(jax.random.fold_in(key, 1), (2, 2, 8)),
                jax.random.normal(jax.random.fold_in(key, 2), (2, 4, 8)),
            ),
            call=lambda mod, x, cond, st, rngs=None: jnp.stack(
                [
                    mod(
                        x[i],
                        cond[i],
                        temporal_mask=None,
                        social_mask=None,
                        scene_tokens=st[i],
                        scene_mask=None,
                        dropout_key=rngs.dropout() if rngs is not None else None,
                    )
                    for i in range(x.shape[0])
                ]
            ),
            has_dropout=True,
            rng_streams=("dropout",),
        ),
        "diffav.models.factorized_backbone.FactorizedSceneBackbone": nnx_conformance.Case(
            build=_build_backbone,
            inputs=lambda key: (
                jax.random.normal(key, (2, 2, 3, 4)),
                jnp.array([1, 2], dtype=jnp.int32),
                jax.random.normal(jax.random.fold_in(key, 1), (2, 2, 8)),
                jax.random.normal(jax.random.fold_in(key, 2), (2, 4, 8)),
            ),
            call=lambda mod, traj, t, ctx, st, rngs=None: jnp.stack(
                [
                    mod(traj[i], t[i], ctx[i], scene_tokens=st[i], rngs=rngs)
                    for i in range(traj.shape[0])
                ]
            ),
            has_dropout=True,
            rng_streams=("dropout",),
        ),
        "diffav.models.trajectory_diffusion.TrajectoryDiffusionModel": nnx_conformance.Case(
            build=_build_diffusion,
            inputs=lambda key: (
                jax.random.normal(key, (2, 2, 3, 4)),
                jnp.array([1, 2], dtype=jnp.int32),
                jax.random.normal(jax.random.fold_in(key, 1), (2, 2, 8)),
            ),
            call=lambda mod, traj, t, ctx, rngs=None: jnp.stack(
                [mod.predict_noise(traj[i], t[i], ctx[i], rngs=rngs) for i in range(traj.shape[0])]
            ),
            has_dropout=True,
            rng_streams=("dropout",),
        ),
        "diffav.models.trajectory_flow._BatchedSceneVelocityAdapter": nnx_conformance.Case(
            build=lambda rngs: _BatchedSceneVelocityAdapter(_build_backbone(rngs)),
            inputs=lambda key: (
                jax.random.normal(key, (2, 2, 3, 4)),
                jnp.array([0.25, 0.75], dtype=jnp.float32),
                jax.random.normal(jax.random.fold_in(key, 1), (2, 2, 8)),
                jax.random.normal(jax.random.fold_in(key, 2), (2, 4, 8)),
            ),
            call=lambda mod, traj, t, ctx, st, rngs=None: mod(
                traj,
                t,
                conditioning={"scene_context": ctx, "scene_tokens": st},
                rngs=rngs,
            ),
            has_dropout=True,
            rng_streams=("dropout",),
        ),
        "diffav.models.trajectory_flow.TrajectoryFlowModel": nnx_conformance.Case(
            build=_build_flow,
            inputs=lambda key: (
                jax.random.normal(key, (2, 2, 3, 4)),
                jnp.array([0.25, 0.75], dtype=jnp.float32),
                jax.random.normal(jax.random.fold_in(key, 1), (2, 2, 8)),
            ),
            call=lambda mod, traj, t, ctx, rngs=None: mod.velocity(
                traj,
                t,
                ctx,
                rngs=rngs,
            ),
            has_dropout=True,
            rng_streams=("dropout",),
        ),
        "diffav.occupancy.flow_model.OccupancyFlowModel": nnx_conformance.Case(
            build=lambda rngs: OccupancyFlowModel(
                OccupancyFlowConfig(
                    grid_resolution=8,
                    temporal_horizon=2,
                    num_agent_types=2,
                    num_map_channels=2,
                    hidden_channels=4,
                    modes_per_scale=(2,),
                    num_layers_per_scale=(1,),
                    use_cross_scale_attention=False,
                    use_gradient_checkpointing=False,
                ),
                rngs=rngs,
            ),
            inputs=lambda key: (
                jax.random.uniform(key, (2, 8, 8, 2)),
                jax.random.normal(jax.random.fold_in(key, 1), (2, 8, 8, 2)),
                jax.random.uniform(jax.random.fold_in(key, 2), (2, 8, 8, 2)),
            ),
            call=lambda mod, occ, fl, mp: _call_occupancy_batch(mod, occ, fl, mp),
        ),
        "diffav.sensor.nerf_renderer.NeRFRenderer": nnx_conformance.Case(
            build=lambda rngs: NeRFRenderer(
                NeRFRendererConfig(
                    height=2,
                    width=2,
                    num_samples=4,
                    context_dim=8,
                    hidden_dim=8,
                    num_frequencies=2,
                ),
                rngs=rngs,
            ),
            inputs=lambda key: (
                jax.random.normal(key, (2, 3, 8)),
                jax.random.normal(jax.random.fold_in(key, 1), (2, 3)),
            ),
            call=lambda mod, ctx, pos: jax.vmap(
                lambda c, p: mod.render_scene(c, CameraPose(position=p, rotation=jnp.eye(3)))
            )(ctx, pos),
        ),
    }


def _call_occupancy_batch(
    mod: Any,
    occ: jax.Array,
    fl: jax.Array,
    mp: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    preds = [
        mod(OccupancyGrid(occupancy=occ[i], flow=fl[i], map_features=mp[i]))
        for i in range(occ.shape[0])
    ]
    return (
        jnp.concatenate([p.occupancy for p in preds], axis=0),
        jnp.concatenate([p.flow for p in preds], axis=0),
    )


CASES = _conformance_cases()


def _class_of(name: str) -> str:
    return name.partition("#")[0]


def test_nnx_premises_hold() -> None:
    """Substrax NNX premises hold under the locked Flax/JAX release."""
    nnx_premises.check_premises()


def test_nnx_source_rules_clean() -> None:
    """Zero static NNX source-rule findings exist across src/diffav."""
    findings = nnx_rules.findings(REPO_ROOT, ("src/diffav",))
    assert findings == [], f"NNX source-rule findings: {findings}"


def test_source_scans_clean() -> None:
    """No import-time env mutations, logging side effects, or unguarded meshes exist."""
    paths = source_scans.python_files(REPO_ROOT, ("src/diffav",))
    assert paths, "expected at least one diffav source module"
    for path in paths:
        assert source_scans.import_time_lines(path, source_scans.writes_environment) == []
        assert source_scans.import_time_lines(path, source_scans.configures_logging) == []
        assert source_scans.unguarded_make_mesh_calls(path.read_text(encoding="utf-8")) == []


OPTIONAL_EXTRA_MODULES: frozenset[str] = frozenset(
    {
        "diffav.adapters.wod.tf_converter",
    }
)


def test_every_nnx_module_has_a_case_or_an_exemption() -> None:
    """Every concrete pure-JAX nnx.Module in diffav is either tested or explicitly exempted."""

    def _fail_unless_optional(name: str) -> None:
        if name not in OPTIONAL_EXTRA_MODULES:
            msg = f"Unexpected import failure in pure-JAX package {name!r}"
            raise ImportError(msg)

    classes: set[str] = set()
    for info in pkgutil.walk_packages(
        diffav.__path__,
        f"{diffav.__name__}.",
        onerror=_fail_unless_optional,
    ):
        if info.ispkg or info.name in OPTIONAL_EXTRA_MODULES:
            continue
        mod = importlib.import_module(info.name)
        classes.update(nnx_conformance.module_classes(mod))

    assert "diffav.models.factorized_backbone.FactorizedSceneBackbone" in classes
    covered = {_class_of(name) for name in CASES}
    assert sorted(classes - covered - set(EXEMPT)) == []
    assert sorted(covered & set(EXEMPT)) == []
    assert sorted((covered | set(EXEMPT)) - classes) == []


def test_full_package_module_classes_registered_with_optional_extras() -> None:
    """With optional extras installed, full recursive package scan matches registered modules."""
    pytest.importorskip("tensorflow")
    classes = set(nnx_conformance.module_classes(diffav))
    covered = {_class_of(name) for name in CASES}
    assert sorted(classes - covered - set(EXEMPT)) == []


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_module_passes_nnx_conformance_checks(case_name: str) -> None:
    """Every registered module passes all applicable substrax NNX conformance checks."""
    case = CASES[case_name]
    for check_fn, predicate in nnx_conformance.CHECKS.values():
        if predicate(case):
            check_fn(case)


def test_tree_mode_subprocess_smoke() -> None:
    """TrajectoryDiffusionModel trains, differentiates, and samples under NNX_GRAPH_MODE=false."""
    program = """
import flax
import jax
import jax.numpy as jnp
from flax import nnx
from diffav.models.trajectory_diffusion import (
    DiffusionScheduleConfig,
    TrajectoryDiffusionConfig,
    TrajectoryDiffusionModel,
)
from diffav.models.trajectory_flow import (
    _BatchedSceneVelocityAdapter,  # pyright: ignore[reportPrivateUsage]
    FlowScheduleConfig,
    TrajectoryFlowConfig,
    TrajectoryFlowModel,
)

assert flax.config.nnx_graph_mode is False, f"expected tree mode, got {flax.config.nnx_graph_mode}"

cfg = TrajectoryDiffusionConfig(
    hidden_dim=8,
    num_heads=2,
    num_blocks=1,
    mlp_ratio=2.0,
    dropout_rate=0.1,
    future_steps=3,
    num_agents_max=2,
    state_dim=4,
    context_dim=8,
    schedule=DiffusionScheduleConfig(num_timesteps=4),
)
model = TrajectoryDiffusionModel(cfg, rngs=nnx.Rngs(params=jax.random.key(0)))
traj = jax.random.normal(jax.random.key(1), (2, 3, 4))
ctx = jax.random.normal(jax.random.key(2), (2, 8))

@nnx.jit
def step_loss(m: TrajectoryDiffusionModel, k: jax.Array) -> jax.Array:
    return m.compute_loss(traj, ctx, key=k)

loss, grads = nnx.value_and_grad(step_loss)(model, jax.random.key(3))
assert bool(jnp.isfinite(loss))
assert any(bool(jnp.any(g != 0)) for g in jax.tree.leaves(grads))

model.eval()
pred = model.sample(ctx, key=jax.random.key(4))
assert pred.trajectories.shape == (2, 3, 4)
assert bool(jnp.isfinite(pred.trajectories).all())

flow_cfg = TrajectoryFlowConfig(
    hidden_dim=8,
    num_heads=2,
    num_blocks=1,
    mlp_ratio=2.0,
    dropout_rate=0.1,
    future_steps=3,
    num_agents_max=2,
    state_dim=4,
    context_dim=8,
    schedule=FlowScheduleConfig(num_steps=3),
)
flow_model = TrajectoryFlowModel(flow_cfg, rngs=nnx.Rngs(params=jax.random.key(10)))

@nnx.jit
def flow_step_loss(m: TrajectoryFlowModel, k: jax.Array) -> jax.Array:
    loss_val, _ = m.compute_loss(traj, ctx, key=k)
    return loss_val

flow_loss, flow_grads = nnx.value_and_grad(flow_step_loss)(flow_model, jax.random.key(11))
assert bool(jnp.isfinite(flow_loss))
assert any(bool(jnp.any(g != 0)) for g in jax.tree.leaves(flow_grads))

flow_model.eval()
flow_pred = flow_model.sample(ctx, key=jax.random.key(12))
assert flow_pred.trajectories.shape == (2, 3, 4)
assert bool(jnp.isfinite(flow_pred.trajectories).all())
"""
    result = run_python(
        program,
        timeout=60.0,
        env={"NNX_GRAPH_MODE": "false"},
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, f"Tree-mode subprocess failed:\n{result.stdout}\n{result.stderr}"


def test_stateful_datarax_encoders_and_weather_jit_in_train_and_eval_modes() -> None:
    """Stochastic datarax encoders/augmentations jit cleanly in train and eval modes."""
    from datarax.core.element_batch import Element

    from diffav.core.types import FusionStrategy
    from diffav.data.encoders import (
        AgentEncoder,
        AgentEncoderConfig,
        LiDAREncoder,
        LiDAREncoderConfig,
        MapEncoder,
        MapEncoderConfig,
        SceneFusionConfig,
        SceneFusionOperator,
    )
    from diffav.sensor.weather import (
        FogAugmentation,
        FogConfig,
        GlareAugmentation,
        GlareConfig,
        RainAugmentation,
        RainConfig,
    )

    key = jax.random.key(42)

    agent = AgentEncoder(
        AgentEncoderConfig(embed_dim=16, num_heads=2, mlp_hidden=32, dropout_rate=0.2),
        rngs=nnx.Rngs(0),
    )
    agent_el = Element(
        data={
            "stacked_history": jnp.ones((3, 32), dtype=jnp.float32),
            "state/all/valid": jnp.ones((3, 11), dtype=jnp.int32),
        }
    )

    lidar = LiDAREncoder(
        LiDAREncoderConfig(embed_dim=16, num_points=8, dropout_rate=0.2),
        rngs=nnx.Rngs(0),
    )
    lidar_el = Element(
        data={
            "lidar/points": jnp.ones((16, 3), dtype=jnp.float32),
            "lidar/features": jnp.ones((16, 2), dtype=jnp.float32),
            "lidar/valid": jnp.ones((16,), dtype=jnp.int32),
        }
    )

    map_enc = MapEncoder(
        MapEncoderConfig(embed_dim=16, num_egnn_layers=1, max_polylines=4, dropout_rate=0.2),
        rngs=nnx.Rngs(0),
    )
    map_el = Element(
        data={
            "roadgraph_samples/xyz": jnp.ones((8, 3), dtype=jnp.float32),
            "roadgraph_samples/dir": jnp.ones((8, 3), dtype=jnp.float32),
            "roadgraph_samples/type": jnp.ones((8, 1), dtype=jnp.int32),
            "roadgraph_samples/id": jnp.arange(8, dtype=jnp.int32).reshape(8, 1) // 2,
            "roadgraph_samples/valid": jnp.ones((8, 1), dtype=jnp.int32),
        }
    )

    fusion = SceneFusionOperator(
        SceneFusionConfig(
            input_fields=["a", "b"],
            output_fields=["scene_embedding"],
            embed_dim=16,
            num_heads=2,
            dropout_rate=0.2,
            fusion_strategy=FusionStrategy.CROSS_ATTENTION,
        ),
        rngs=nnx.Rngs(0),
    )
    fusion_el = Element(data={"a": jnp.ones((2, 16)), "b": jnp.ones((2, 16))})

    img_el = Element(data={"image": jnp.full((8, 8, 3), 0.5, dtype=jnp.float32)})
    weather_ops = [
        (
            RainAugmentation(
                RainConfig(field_key="image", stochastic=True, stream_name="augment"),
                rngs=nnx.Rngs(params=0, augment=1),
            ),
            img_el,
            "image",
        ),
        (
            FogAugmentation(
                FogConfig(field_key="image", stochastic=True, stream_name="augment"),
                rngs=nnx.Rngs(params=0, augment=1),
            ),
            img_el,
            "image",
        ),
        (
            GlareAugmentation(
                GlareConfig(field_key="image", stochastic=True, stream_name="augment"),
                rngs=nnx.Rngs(params=0, augment=1),
            ),
            img_el,
            "image",
        ),
    ]

    for op, elem, out_key in [
        (agent, agent_el, "agent_emb"),
        (lidar, lidar_el, "lidar_emb"),
        (map_enc, map_el, "map_emb"),
        (fusion, fusion_el, "scene_embedding"),
        *weather_ops,
    ]:
        op.train()
        with pytest.raises(ValueError, match=type(op).__name__):
            op.apply(elem)

        @nnx.jit
        def _run_train(m: Any, e: Element, k: jax.Array, field: str = out_key) -> jax.Array:
            return m.apply(e, key=k).data[field]

        train_out = _run_train(op, elem, key)
        assert bool(jnp.all(jnp.isfinite(train_out)))

        op.eval()

        @nnx.jit
        def _run_eval(m: Any, e: Element, field: str = out_key) -> jax.Array:
            return m.apply_deterministic(e).data[field]

        eval_out_a = _run_eval(op, elem)
        eval_out_b = _run_eval(op, elem)
        assert bool(jnp.all(jnp.isfinite(eval_out_a)))
        assert bool(jnp.array_equal(eval_out_a, eval_out_b))
