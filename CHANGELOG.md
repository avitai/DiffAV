# Changelog

All notable changes to DiffAV are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security

- The lock moves anyio from 4.12.1 to 4.14.2 for CVE-2026-63374 and CVE-2026-64847; nothing else moves. 4.14.2 is the first fixed release; 4.15.1 needs typing-extensions 4.16.0, which a single-package upgrade does not allow to move.
- Upgrade locked `filelock` from `4.2.4` to `4.3.3` for the 30 PyPI advisories against `4.2.4` (`CVE-2026-144333` through `CVE-2026-144405`, fixed in `4.3.0`).

### Breaking

- Bump `SCENE_BACKBONE_ARCHITECTURE_VERSION` from `4` to `5`: convert
  `FactorizedSceneBackbone` to a scanned homogeneous block stack
  (`@nnx.split_rngs` + `@nnx.vmap` + `substrax.control_flow.scan` with
  `dots_with_no_batch_dims_saveable` remat), add scene-level `(A, M)` SE(2)
  pair-bias map cross-attention and `(A, A)` SE(2) social pair-bias attention,
  upgrade `MapEncoder` to a distance-prioritized 2-stage masked PointNet +
  `SE2PairBiasAttention`, add `TrafficLightEncoder` (`Modality.TRAFFIC_LIGHT`),
  enrich `AgentEncoder` with velocity/yaw/box/type embeddings, upgrade
  `SceneFusionOperator` to Pre-Norm residual SE(2) attention with optional even
  token padding, and use post-fusion agent tokens as the adaLN anchor in
  `MapConditionedTrajectoryModel` (returning `scene_token_pose` from
  `encode_conditioning` for exact train/eval/steering/DPO parity).
- Bump `SCENE_BACKBONE_ARCHITECTURE_VERSION` from `3` to `4`: replace hand-rolled
  `nnx.Linear` + trailing `nnx.silu` adaLN projections in `FactorizedSceneBackbone`
  (which clamped shifts, scales, and gates to `>= -0.27846`) with
  `artifex.generative_models.core.layers.conditioning.AdaptiveLayerNormModulation`
  (`SiLU -> Linear`, zero-initialized) and wire `flash_dot_product_attention` with
  `attention_dropout_rngs` into all temporal, social, and map cross-attention sublayers.
- Remove internal `dpo_loss_from_log_probs` helper; delegate all DPO and SimPO
  preference-loss computation (including map-conditioned DPO via a single-pass
  pre-encoded `_MapConditionedELBOScorer`) directly to `artifex`'s `DPOTrainer`
  and `DPOConfig(simpo_gamma=...)`.

### Fixed

- Center `roadgraph_samples/xyz[:, 2]` and `state/all/z` around ego `z` and ego-normalize `traffic_light_state/all/{x,y}` in `AgentNormalizationOperator`; prioritize `is_sdc`, `tracks_to_predict`, `objects_of_interest`, and nearest valid neighbors in `WODSource` and `prepare_padded_scene` / `prepare_padded_scene_jax`; restrict `AgentEncoder` validity masking to history timesteps only; export `wod_object_type_to_motion_index`.
- Forward `agent_valid_mask` in `MapConditionedEvaluator` and `map_conditioned_steering`, thread `valid_mask` through `denoising_log_prob` and `map_conditioned_dpo_loss`, apply EMA decay warmup `min(decay, (1 + step) / (10 + step))` in `MapConditionedTrainer`, compute and clip guidance gradients in physical space with exact JVP pullback, and thread `offroad_chunk_size` through adversarial guidance and scoring.
- Upgrade `select_representative_modes` to pure-JAX `lax.scan` density-seeded Lloyd trajectory clustering with length-adaptive NMS radius (`adaptive_nms_radius`), circular heading averaging, and normalized cluster weights (`select_representative_modes_with_probs`).
- Align WOSAC 2025 evaluation with the challenge specification: `0.001` Bernoulli smoothing pseudocount, optional history prepend eliminating left-edge kinematic `NaN`s, 4-corner upright 3D box road-edge distance, `{SDC} ∪ tracks_to_predict` evaluated-agent masking, and `min_fde_clustered` / `miss_rate_clustered` reporting in `benchmarks/eval_wod_baseline.py` (default `realism_rollouts=32`).

### Changed

- Update `pyproject.toml` PyPI description and keywords to match current
  capabilities; thread optional strided DDIM sampling (`num_sampling_steps`,
  `ddim_eta`) through `MapConditionedTrajectoryModel`,
  `sample_scene_candidates`, `build_scene_pairs`, `map_sensitivity`,
  `MapConditionedEvaluator`, `scripts/train_wod.py`, and the WOD steering
  benchmarks; add reproducible held-out baseline evaluation in
  `benchmarks/eval_wod_baseline.py` and wire `--task eval` into
  `deploy/modal_app.py` with `wod-physics-v4` defaults.
- Align public documentation (`README.md`, `docs/index.md`, `docs/getting-started/`,
  `docs/user-guide/`, `docs/development/`, `docs/examples.md`, `examples/README.md`,
  and `deploy/README.md`) with current capabilities, adding the `Planners & Safety
  Shields` user guide (`docs/user-guide/planners.md`), updating `TrajectoryFlowModel`,
  `FactorizedSceneBackbone` v4, STL / Flow-GRPO / rewarded weight-soup alignment,
  10-feature `WosacMetametric` / `wosac_oracle` / paired promotion gates,
  `DrivingSceneBatch`, `segment_sum` map pooling, 6-contract `import-linter`
  architecture docs, fixing outdated `CompositeOperatorModule` / `VoxelModel` /
  `MotionMetrics` code examples, removing local host paths from `deploy/README.md`,
  and adding automated syntax, import, public-hygiene, and live snippet execution
  tests in `tests/core/test_docs_contracts.py`.
- Enforce `import-linter` `acyclic_siblings` contract across all `diffav`
  subpackages, replace dense `(B, S, num_bins)` one-hot summation in
  `evaluation/estimators.py` with `O(B * num_bins)` vmapped `jnp.bincount`,
  coalesce host syncs in `alignment/dpo_trainer.py` and `alignment/weight_soup.py`,
  hoist route sanitization outside `jax.lax.scan` in `planners/mpc_shield.py`,
  and forward `valid_mask` into `TrajectoryTrainer._measure_flops_if_due`.
- Fix `jax.numpy_dtype_promotion("strict")` crashes and `NaN`-mask coercion across
  `core/{geometry,masks}`, `data/{encoders/agent,operators,scenario_prep}`,
  `evaluation/{metrics,estimators}`, and `models/{trajectory_diffusion,trajectory_flow}`,
  re-export `to_bool_mask`, `validate_non_negative`, and `validate_positive_int`
  from `diffav.core`, reject out-of-range/non-finite `ddim_eta` outside `[0, 1]`,
  and clamp `float16` distance/delta sentinels in `core/geometry.py` and
  `sensor/nerf_renderer.py` to dtype-safe finite ceilings under `jax.debug_infs(True)`.
- Adopt `substrax.control_flow.scan(..., kind="lax", remat=RematConfig(prevent_cse=False))`
  across diffusion sampling (`models/trajectory_diffusion.py`) and stratified ELBO scans
  (`alignment/dpo_trainer.py`, `api/map_conditioned.py`), zero-allocation
  `substrax.checkpoint.to_shape_dtype_struct` restore templates (`models/checkpointing.py`),
  and optional `x0_projection` forwarding in `TrajectoryFlowModel.sample`
  (`models/trajectory_flow.py`).
- Advance sibling dependency pins to `substrax>=0.1.50,<0.1.51`, `calibrax>=0.1.37,<0.1.38`,
  `datarax>=0.1.25,<0.1.26`, `avitai-artifex>=0.1.26,<0.1.27`, and `opifex>=0.2.29,<0.2.30`;
  reuse single-pass `bootstrap_p_value_from_interval` in `evaluation/promotion.py` (3x fewer
  bootstrap/BCa jackknife passes) and add a single-rounding `eta == 0.0` fast path in
  `TrajectoryDiffusionModel.ddim_step`.
- `core/geometry.py`: select nearest road-edge segments by squared z-stretched 3D
  distance and evaluate planar `safe_norm` and convexity sign only on the winning
  segment (`2*N*P*S -> N` square roots), with pre-arithmetic `double-where` masking
  for invalid padded polyline vertices.
- `planners/{protocol,pdm_closed,idm}.py`: add `compute_route_left_normals` and
  optional `shifted_route` on `pure_pursuit_steering`, hoisting route normals outside
  `PDMClosedPlanner`'s `vmap`, shifted routes outside `lax.scan` in both
  `PDMClosedPlanner` and `IDMPlanner`, and short-circuiting static zero lateral offset.
- `api/scenario_miner.py`: build `adversarial_search` candidate contexts directly
  while preserving exact PRNG split parity, eliminating the discarded reverse-diffusion
  pass and coalescing host transfers.
- `alignment/{rewards,steering_spine}.py` & `api/{map_conditioned_steering,map_conditioned_dpo}.py`:
  gate `O(A^2 T)` pairwise distance calculation in `compute_scenario_reward` on
  `ScenarioType.ADVERSARIAL`, share adversary road-edge signed distances across reward
  and off-road fractions, and share the frozen tokenizer pass across policy and
  reference in `map_conditioned_dpo` when tokenizer GraphDef and state match.
- `evaluation/{wosac_metametric,promotion}.py` & `sensor/lidar.py`: pass precomputed
  `linear_speed` into `compute_time_to_collision`, check constant diffs on host without
  redundant D2H transfers, and reuse `weights_sum[:, 0]` in `LiDARSimulator.cast_rays`.
- Delegate `mpc_shield` QP fallback custom-JVP wrappers to
  `substrax.solver.select_converged_or_fallback`, SPMD state replication to
  `substrax.spmd.replicate_module_on_mesh`, finite-guarded optimizer creation to
  `substrax.optim.create_optimizer(..., max_consecutive_nonfinite=10)` (removing
  the duplicated wrappers in `diffav.core.training_utils`), and `ddim_step`
  noise reconstruction to `NoiseSchedule.predict_noise_from_start`, while
  sharing trajectory state normalization across diffusion and flow models.
- Expose `bound` (`"hoeffding"`, `"hoeffding_bentkus"`, `"wsr"`) with
  bound-aware finite-sample floors on `calibrate_mrm_guard`, add
  `WODSource.device_columns()` and optional `columns` on `get_records` /
  `get_batch_at` (avoiding compile-time XLA HLO constant embedding), use
  hashable `tuple[str, ...]` fields on `TemporalStackingConfig` and
  `SceneFusionConfig`, and sync `README.md` / `docs/user-guide/models.md` with
  JAX 0.12 and `artifex 0.1.25`.
- Eliminate pure-`float32` catastrophic cancellation in
  `TrajectoryDiffusionModel.ddim_step` (`dir_coeff` algebraic factorization and
  complementary `alpha_prev - alpha_t` switching), tighten `smooth_se2_trajectory`
  Levenberg-Marquardt tolerance to `max(100 * eps, 1e-12)`, mask invalid
  trajectories before normalization in `TrajectoryFlowModel.compute_loss`
  (including `time_valid_mask`-only calls), guard masked division in `_rank01`,
  and replace eager `NaN`/`Inf` masking sentinels across `stl`, `geometry`,
  `clustering`, `protocol`, `metrics`, `wosac_metametric`, and
  `map_conditioned_evaluator` with `substrax.solver.nan_when_false` and finite
  bounds compatible with `jax.debug_nans(True)` and `jax.debug_infs(True)`.
- Pin Avitai foundation dependencies to `substrax>=0.1.47,<0.1.48`,
  `calibrax>=0.1.35,<0.1.36`, `datarax>=0.1.23,<0.1.24`,
  `avitai-artifex>=0.1.25,<0.1.26`, and `opifex>=0.2.28,<0.2.29` (inheriting
  cancellation-free pure-`float32` cosine noise schedules and `orbax-checkpoint`
  `0.12.13`), and delegate continuous promotion non-inferiority and regression
  p-values in `diffav.evaluation.promotion` to
  `calibrax.statistics.bootstrap.bootstrap_p_value` for exact BCa and percentile
  CI/p-value duality.
- Deduplicate Beer-Lambert volume-rendering transmittance quadrature into shared
  `diffav.sensor._transmittance.beer_lambert_weights` for `LiDARRayCaster` and
  `NeRFRenderer`, add `chunk_size` to `diffav.core.geometry.mean_offroad_penalty`
  and delegate `DiffAVPhysicsLoss._compute_boundary_loss` to it, and delegate
  `mean_average_precision` to `calibrax.metrics.functional.classification.average_precision`
  for tie-invariant ranking.
- Pin Avitai foundation dependencies to `substrax>=0.1.46,<0.1.47`,
  `calibrax>=0.1.34,<0.1.35`, `datarax>=0.1.22,<0.1.23`,
  `avitai-artifex>=0.1.24,<0.1.25`, and `opifex>=0.2.27,<0.2.28`, and lift `jax`
  to `>=0.12.1` (locked at `jax==0.12.1` and `flax==0.12.12`).
- Delegate `_rank01` tie-invariant mid-ranking in `diffav.alignment.steering_spine`
  to `calibrax.statistics.ranks.midranks`, masked cross-attention in
  `SceneFusionOperator` to `artifex` `CrossModalAttention(mask=...)`, Min-SNR
  prediction-target loss weighting to `artifex` `weight_for_prediction_type`,
  global-norm potential gradient clipping to
  `PotentialGuidanceConfig(clip_mode="global")`, and inference-mode views across
  `src/` and `scripts/export_stablehlo.py` to `artifex` `inference_view`.
- Route `TrajectoryDiffusionModel.sample` (DDPM and DDIM) through `artifex`
  `run_in_inference_mode` with module-level loop functions so each model structure
  compiles once across repeat calls and distinct weight instances, and make
  `adversary_index`/`victim_index` traced in `_jit_score_scene_candidates` to
  eliminate per-pair XLA recompilations.

### Fixed

- Set `use_fast_variance=False` across all eight `nnx.LayerNorm` layers in
  `data/encoders/{agent,ego,fusion,lidar}.py` and `models/factorized_backbone.py`
  to avoid single-pass `float32` variance cancellation on shifted inputs; reject
  `bool`, `NaN`, and `±Inf` in `core/config.py` and `planners/se2_smoother.py`
  validators (with PEP 357 integer checks on integer config fields); and import
  `datarax` indexed-source helpers in `data/wod_source.py` from public
  `datarax.sources` rather than private `datarax.sources.eager_source`.
- Compute exact `O(N)` analytical Gohberg-Koltracht mixed condition numbers for
  linear weight-soup combinations in `tests/alignment/test_weight_soup.py` (with a
  small-matrix positive control against `substrax.testing.accuracy.mixed_condition_number`)
  to avoid multi-gigabyte dense host Jacobian allocations, and count evaluated
  `planner_fn` calls in `TestAdversarialSearchSemantics.test_explores_exactly_budget_candidates`.
- Filter channel-3 padded polyline vertices and `< 2`-point rows in
  `wosac_oracle._build_wod_protos`; score `PDMClosedPlanner` road-edge off-road
  penalties through `signed_distances_to_road_edges` (`ROAD_EDGE_Z_STRETCH = 3.0`);
  compute paired candidate-minus-baseline differences in `float64` on host before
  converting to `float32` in `diffav.evaluation.promotion`; enforce
  `TrajectoryTrainer._enforce_stability` before checkpoint persistence so unstable
  steps roll back without writing exploded weights to disk; guard
  `idm_acceleration` fractional-exponent powers and `stl.maxish` masked `exp`
  inputs with double-where for finite reverse-mode gradients; and implement
  config-based `__eq__`/`__hash__` on `SafetyReward` for JAX static-argument cache
  reuse.
- Read float64-derived complement schedule arrays (`one_minus_alphas_cumprod`,
  `sqrt_one_minus_alphas_cumprod`, `sqrt_alphas_cumprod`) directly in
  `TrajectoryDiffusionModel.ddim_step` to eliminate `1 - alpha_t` floating-point
  cancellation near `t = 0`, and compute fog attenuation in `FogAugmentation`
  with `-jnp.expm1(-optical_depth)`.
- Sanitize masked trajectory, history, and obstacle inputs before arithmetic and
  projections across `FactorizedSceneBackbone`, `TemporalStackingOperator`,
  `AgentEncoder`, `PDMClosedPlanner`, and `IDMRoutePlanner`; emit exact
  fallback-branch reverse- and forward-mode derivatives on unconverged internal QPs
  in `DifferentiableMPCShieldPlanner` via `substrax.control_flow.ad.filter_custom_jvp`
  (while preserving fail-closed `NaN` tangents on standalone QP calls) and mark
  `SelectiveMRMGuard.mrm_deceleration` static; zero `LiDARRayCaster` intensities on
  non-hit beams and validate cubic voxel grids, positive `NeRFRendererConfig`
  dimensions, `RainConfig.streak_length` in `(0, 1]`, non-empty `measurement_steps`
  in `benchmark_min_ade`, and positive `num_modes`/`nms_radius` in
  `select_representative_modes`.
- Report `NaN` (instead of fabricating `0.0`) from `MapConditionedEvaluator` when
  a scene has zero `tracks_to_predict` agents, exclude empty scenes from aggregate
  `min_ade`, and weight `EvaluationRunner` multi-batch motion metrics by per-type
  agent counts via `MotionMetrics.compute_with_counts`.
- Apply double-where `NaN`-gradient guards before masked arithmetic across
  `TrajectoryDiffusionModel.compute_loss_outputs` (`EPSILON`, `X0`, `V`),
  `adversarial_victim_reward` in `steering_spine`, `_proposal_collision_penalty`
  in `pdm_closed`, `_nearest_lane_for_points` in `wosac_metametric`,
  `ade`/`fde`/`benchmark_min_ade` in `evaluation.metrics`, and
  `MapConditionedEvaluator`, and exclude empty horizons in `benchmark_min_ade`
  (returning `NaN` when every horizon is empty).
- Replace `_rank01`'s `nan_policy="propagate"` call with a zero-weight sort-and-cumsum
  censored mid-rank kernel (`mask=finite_candidates`, `nan_policy="omit"`) so a single
  non-finite rollout candidate never poisons the remaining `K - 1` valid candidates
  while all-non-finite batches still fail closed before any optimizer update.
- Apply full double-where masking before arithmetic in `pairwise_collision_penalty`,
  `BicycleModelConstraint.compute_residuals`, `DiffAVPhysicsLoss` boundary/momentum
  terms, `idm_acceleration`, `cbf_qp_safety_filter`, and `pure_pursuit_steering` so
  masked `NaN` entries never leak `NaN` gradients into valid agents or ego states.
- Evaluate `DPOAlignmentTrainer` physics regularization on the policy model's
  `ᾱ_t`-annealed `x̂₀` reconstruction (so `physics_weight > 0` drives non-zero
  parameter gradients) and pass `reference_model` explicitly to a module-level
  buffer-donating `@nnx.jit` step so reference updates/resharding stay live and no
  bound-method `nnx.jit` reference cycles exist.
- Refactor `TrajectoryTrainer` to use module-level `@nnx.jit(donate_argnames=...)`
  step and scan runners with owned array copies in `_snapshot` for GPU-safe rollback,
  and enable buffer donation on `FlowGRPOSteeringTrainer`, `MapConditionedTrainer`,
  and `_apply_accumulated_dpo_update`.
- Exclude vacuous all-`False` validity features in `WosacMetametric.compute` (reporting
  `NaN` instead of fabricating `exp(0.0) == 1.0`, while batching host scalar syncs),
  replace `_rank01`'s index-biased `jnp.argsort` with tie-invariant average ranks via
  `jax.scipy.stats.rankdata(..., method="average")`, wrap `TrajectoryFlowModel.velocity`
  with deterministic `nnx.view` when `rngs=None`, fold per-scene/per-pair PRNG keys
  in `map_conditioned_dpo` while preserving exact microbatch invariance, and copy
  `nnx.state` snapshots in `tests/models/test_checkpointing.py`.

### Changed

- Register `GuidanceSpec`, `AdversarialGuidance`, and `SteeringGuidance` as JAX
  PyTrees and migrate `_guided_update` to `substrax.control_flow.ad.filter_custom_jvp`,
  removing `static_argnames=("guidance",)` from `_jit_sample_candidates` and
  `_jit_batched_sample` so guided sampling compiles once across distinct scenes,
  agent pairs, and guidance scales; batch `_host_pool_scores` into a single
  `jax.device_get`; replace closure-captured `jax.vmap` in `CameraEncoder` with
  native batched `nnx.Conv`.
- Add pure-JAX static-shape `prepare_padded_scene_jax` and chain flattening,
  `AgentNormalizationOperator`, and target extraction as compiled `datarax.Pipeline`
  stages in `scripts/train_wod.py` under deterministic `with closing(pipeline):`
  (eliminating Device-to-Host-to-Device round-trips), compile `MapConditionedEvaluator`
  mode selection and scene scoring with single-transfer `jax.device_get`.
- Compile `steering_spine.sample_and_score` and `draw_candidates` with deterministic
  `nnx.view` and replace per-call `@nnx.jit` closures in `map_conditioned_steering`
  and `scenario_miner` with a single module-level `@partial(nnx.jit, static_argnames=("guidance",))`
  runner (plus compiled `score_scene_candidates`).
- Replace dynamic boolean indexing (`pred_flat[mask]`) and 12 per-metric host syncs
  in `MotionMetrics.compute` with a static-shape `jax.ops.segment_sum` compiled kernel,
  compile `SimAgentMetrics.compute` with a single batched host transfer, avoid
  mutating `jnp.zeros_like` in `adversarial_metrics`, and batch scalar `jax.device_get`
  syncs across `preferences`, `models.trainer`, `dpo_trainer`, and `flow_grpo_steering`.
- Unify `MapConditionedTrainer` onto `substrax.optim` via `build_optimizer_config`,
  `build_optimizer(model, config)` (**Breaking**), and `create_finite_guarded_optimizer`,
  and stream shuffled out-of-core training batches via `datarax.Pipeline` (`BlockOrder`
  + `HostResources`) in `scripts/train_wod.py` when `--cache-dir` is supplied on
  indexed WOD TFRecords.
- Delegate `FlowConsistencyLoss` in `diffav.occupancy.losses` to
  `opifex.core.physics.continuity.continuity_residual_loss` (midpoint
  time discretization on interior cells with physical `cell_sizes_m`), and
  register `OccupancyGrid` and `OccupancyGridPrediction` as JAX PyTrees.
- Add `MapConditionedTrajectoryModel.sample_given_conditioning` so
  `MapConditionedEvaluator` and `map_conditioned_steering` encode each scene
  once across all rollouts under `nnx.jit`, compile `ScenarioMiner` rollout
  and adversarial sampling loops with batched device transfers and
  `steer_step_device`, and eliminate `DifferentiableMPCShieldPlanner`'s
  redundant 20-step IDM scan and duplicate `pure_pursuit_steering` pass.
- Replace quadratic/cubic memory hotspots with bounded-memory JAX primitives:
  `one_to_many_rounded_box_distances` (`O(N)`) in `pdm_closed`, online-softmax
  `jax.lax.associative_scan` (`O(T^2)`) in `Until.robustness`, `jax.ops.segment_sum`
  with double-where masking in `MapEncoder`, `jax.lax.map` chunked nearest-lane
  search in `WosacMetametric`, and `jax.lax.scan` chunked rasterization in
  `OccupancyRasterizer`.
- Propagate optional `(A, T)` and `(B, A, T)` `valid_mask` with double-where
  NaN-gradient protection across `mean_offroad_penalty` and all four
  `SafetyReward` components (`CollisionReward`, `KinematicReward`,
  `BoundaryReward`, `ComfortReward`), guard `FlowGRPOSteeringTrainer`'s
  optimizer with `create_finite_guarded_optimizer`, and log a warning in
  `scripts/train_wod.py` when `--cache-dir` is ignored on non-indexed streams.
- Cache the compiled `nnx.jit` scan runner in `TrajectoryTrainer.train_epoch_scanned`
  (passing traced epoch, key, road edges, and validity masks) and fuse
  `ScenarioMiner.adversarial_search` perturbation steps inside a cached `@nnx.jit`
  `jax.lax.scan` loop with zero per-step host syncs.
- Compile `FlowGRPOSteeringTrainer` rollout, reward scoring, and Dr.GRPO updates into
  cached `@nnx.jit` runners with non-mutating deterministic `nnx.view` evaluation (safe
  for `dropout_rate > 0` in train mode) and a device-resident `steer_step_device`
  entrypoint. Delegate `DPOAlignmentTrainer.compute_dpo_loss` directly to
  `artifex.generative_models.training.rl.DPOTrainer.create_loss_fn()` on shared-key
  `PreferenceBatch` inputs, aligning `DPOAlignmentMetrics` with `chosen_log_ratio` and
  `rejected_log_ratio` (**Breaking**).
- Complete `datarax` source protocols on `WODSource`: cache `element_spec()`, implement
  resumable `StreamHostRead.iter_batches` for GZIP `STREAM_IDS` shards, implement
  `order_working_bytes` via `datarax.core.block_order.buffer_bytes`, and support traced
  `get_records`/`get_batch_at` on indexed TFRecord shards via `jax.experimental.io_callback`
  with `stop_gradient`. Add optional `--cache-dir` `datarax.pipeline.materialize()`
  support to `scripts/train_wod.py`.
- Wire `evaluate_bakeoff_ladder` (`calibrax.statistics.ladder.evaluate_baseline_ladder`)
  into `benchmarks/steering_bakeoff.py`, include `diffav.planners` in CI wheel import
  smoke checks, pin the resilient `substrax` `audit-lock` workflow revision, and update
  `README.md` and `docs/api/index.md` to reflect flow matching, Flow-GRPO, map-conditioned
  models, and `substrax` format-3 checkpointing.
- Upgrade Avitai sibling dependencies to closed minor ranges: `substrax>=0.1.45,<0.1.46`,
  `calibrax>=0.1.32,<0.1.33`, `datarax>=0.1.20,<0.1.21`,
  `avitai-artifex>=0.1.21,<0.1.22`, and `opifex>=0.2.24,<0.2.25`, with `flax>=0.12.12`,
  `flatbuffers>=25.12`, `google-crc32c>=1.8`, `optax>=0.2.9`, `jax>=0.11.1,<0.11.2`,
  `deptry>=0.25.1` and
  `utilifex>=0.1.1,<0.2.0` in `dev`, `tf-keras>=2.20.0` in `wod`, and
  `substrax[notebooks,testing]>=0.1.45,<0.1.46` in `test`. Rename the `[gpu]` optional
  extra to `[cuda12]` and replace deprecated `XLA_PYTHON_CLIENT_MEM_FRACTION` settings
  with `XLA_CLIENT_MEM_FRACTION`. Migrate `area_under_risk_coverage` to
  `calibrax.metrics.functional.uncertainty`, import `payload` from public `datarax.sources`,
  and delegate Pareto front selection directly to `calibrax.analysis.pareto_nondominated_indices`
  (removing the duplicate helper in `diffav.evaluation.promotion`).
- Move `tensorflow>=2.20.0` out of core runtime dependencies into the optional
  `diffav[wod]` extra (`diffav.adapters.wod.tf_converter`), decode WOD Motion TFRecords
  natively in `WODSource` via `datarax.sources.iter_tfrecord_records` (Castagnoli CRC32C
  verification and automatic GZIP handling) plus bounds-checked NumPy `Example` wire
  parsing, and enforce both the `type = "layers"` contract covering every `diffav`
  subpackage and explicit `forbidden` contracts preserving domain isolation
  (`models -> data`, `alignment -> data`, `evaluation -> {data, models, occupancy, sensor}`).
- Delegate Continuous Integration quality, test, coverage, documentation, build, and
  scheduled dependency-audit lanes to `substrax` reusable `python-gates.yml`, pair and
  execute tutorials via `substrax-notebooks` and `examples.yml`, add `codspeed.yml`, and
  enforce strict Pyright and expanded Ruff rule sets.
- Switch all Flax NNX modules and `artifex` encoder/backbone layers to stateless
  `keep_rngs=False` mode management via `.train()`, `.eval()`, and `nnx.view`, threading
  explicit call-time `rngs` and `key` arguments throughout sampling, tokenization,
  training, and evaluation.
- Decompose `TrajectoryDiffusionConfig`, `TokenizerConfig`, `TrainingConfig`, and
  `DiffAVPhysicsConfig` into focused sub-configurations, and migrate floating-point
  test assertions to problem-conditioned `substrax.testing.accuracy` bounds.
- Replace `+ 1e-8` denominators and unguarded norms across physics, alignment, sensor,
  data, and evaluation modules with `substrax.math` (`safe_norm`, `safe_hypot`,
  `safe_divide`, `safe_atan2`) and `optax.tree.norm`, rewrite `BicycleModelConstraint`
  and `AckermanSteeringConstraint` in division-free product form via `flat_bottom_excess`
  with per-`AgentType` holonomic pedestrian exemptions, and wrap relative headings into
  `[-pi, pi]` in `AgentNormalizationOperator`.
- Replace `opifex` `ParamEMA` in `MapConditionedTrainer` with `flax.nnx.EMA` filtered
  to `nnx.Param`, align `OccupancyFlowConfig.grid_size_m` default to `80.0` m with
  rectangular `(height, width)` `grid_resolution` support, and orient
  `FlowConsistencyLoss` spatial derivatives (`axis_signs=(-1.0, -1.0)`) to match
  `SceneRasterizer`'s BEV coordinate chart.
- Optimizers come from `substrax.optim`: opifex 0.2.7 removed its `OptimizerConfig` and
  `create_optimizer`. `create_optimizer(model, config)` returns the `nnx.Optimizer`
  directly, gradient clipping is `gradient_clip_norm`, and a learning-rate schedule is an
  optax schedule passed as `learning_rate` (`schedule_type`, `peak_value` and the step
  counts are gone). The physics-informed tutorial's warmup-cosine is now
  `optax.warmup_cosine_decay_schedule` peaking at 2e-4. The trainer reports the learning
  rate read from the optimizer state inside the jitted step, and `nan` for an optimizer
  that carries none.
- Checkpoints are written in substrax's format 3: the model and optimizer are separate
  items beside a record holding the epoch, the metrics with `loss`, diffav as the producer
  and the architecture version. Pre-format-3 checkpoints are refused with
  `CheckpointCorruptError`. `CheckpointConfig.checkpoint_dir`
  is required: a shared default let two runs collide at the same steps.
- `scripts/train_wod.py` refuses a `--checkpoint-dir` that already holds checkpoints,
  before reading any data: a run trains from step 0 and the store refuses a step that
  exists or lies below the latest, so the first save would otherwise fail after
  `--checkpoint-every` steps. The Modal launcher's `--checkpoint` names the root on the
  Volume for every task, defaulting to the staged `wod-physics-tier0`; a training run
  passes an unused one.
- The five examples that save figures resolve their directory through
  `substrax.artifacts.resolve_output_dir("examples")`: with `AVITAI_OUTPUT_DIR` set the
  figures land in `examples` under it (`AVITAI_OUTPUT_DIR="$PWD/docs/assets/images"`
  regenerates the documentation figures in place), otherwise in a per-process temporary
  directory. `DIFFAV_EXAMPLES_OUTPUT_DIR` is gone. Example synchronization, check, and
  execution run through `[tool.substrax.examples]` and `substrax-notebooks`.
- Requires `datarax>=0.1.10`, whose operators take the record's PRNG key as the fourth
  argument of `apply` and draw from it; `generate_random_params` is gone. The rain, fog and
  glare augmentations draw each record's intensity from that key in stochastic mode,
  uniformly in `[0, intensity)`, and refuse to run without one rather than give every
  record the configured value; the deterministic operators name the argument `key` and
  ignore it. The lock moves datarax from 0.1.9 to 0.1.10 and substrax from 0.1.5 to 0.1.7.
- No stored checkpoint restores into a model built by this release, for two reasons.
  artifex 0.1.3 (2026-08-01) added `one_minus_alphas_cumprod` and
  `one_minus_alphas_cumprod_prev` to the noise schedule's state, and every checkpoint
  written before it (`wod-mini`, `wod-physics-tier0`, `wod-physics-showcase`) lacks the two
  leaves, so `DiffAVCheckpointManager`, which restores raw module state, has refused them
  since the lock took artifex 0.1.5. A checkpoint of a model that embeds a `SceneTokenizer`
  (`wod-physics-tier0`, `wod-physics-showcase`) additionally carries operator `rngs` and
  statistics leaves that datarax 0.1.10 no longer keeps. The examples that restore
  `wod-mini` fall back to an untrained model only when the directory is absent, as it is in
  CI; with the directory present they raise `CheckpointCorruptError`.

### Removed

- Remove unused direct runtime dependencies (`orbax-checkpoint`, `chex`, `grain`,
  `jaxtyping`, `jaxlib`, `tensorflow-datasets`, `protobuf`, `scipy`, `psutil`),
  PEP 735 `[dependency-groups]` in favor of `[project.optional-dependencies]`,
  `OccupancyFlowConfig.attention_heads`
  (dropped by `opifex 0.2.21`), duplicated environment and
  notebook scripts (`scripts/setup_env.py`, `scripts/jupytext_converter.py`,
  `scripts/validate_examples.py`), `substrax.testing.run_example` harness
  (`tests/examples/test_examples.py`), `deterministic=` call-time keyword arguments, and
  implicit zero-seed PRNG fallbacks.

### Added

- Add strided DDIM sampling (`ddim_step`, `num_sampling_steps`, `ddim_eta`, `ddim_skip_type`)
  to `TrajectoryDiffusionModel` following `artifex.DDIMModel` schedules.
- Add `TrajectoryFlowModel`, `TrajectoryFlowConfig`, and `FlowScheduleConfig` in
  `diffav.models.trajectory_flow`, composing `FactorizedSceneBackbone` with
  `artifex.generative_models.models.flow.FlowMatchingModel` and `FlowTrainer` (Euler,
  Midpoint, RK4 ODE integration and optional Sinkhorn minibatch optimal transport coupling).
- Add `SteeringStrategy.FLOW_GRPO` and `FlowGRPOSteeringTrainer` in
  `diffav.alignment.flow_grpo_steering`, composing `artifex` `rollout_flow_grpo_window`,
  `FlowGRPOPolicyAdapter`, and `GRPOTrainer` (Dr.GRPO default), wired into
  `ScenarioMiner.steer` and `benchmarks/steering_bakeoff.py`.
- Implement `datarax` `IndexedHostRead`, `IndexedHostReadWithProvenance`, and
  `SourceIdentified` protocols on `WODSource` with O(1) uncompressed TFRecord byte-offset
  random access (`datarax.sources.record_index` + `ShardIndex`), `HostRead.GIL_FREE` /
  `GIL_BOUND` metadata, `get_records`, `read_with_provenance`, and `element_spec()`,
  unlocking `datarax.pipeline.materialize()` and global shuffling (`Pipeline(..., shuffle=True)`).
- Add on-manifold `SE(2)` trajectory smoothing (`smooth_se2_trajectory`, `SE2SmootherConfig`,
  `SE2SmootherResult` in `diffav.planners.se2_smoother`) composing `opifex.geometry.algebra.SE2Group`
  and `opifex.solvers.nonlinear_least_squares.LevenbergMarquardt` (`blockwise=True`, thin
  Householder QR, optional Coleman-Li corridor bounds, and `ImplicitAdjoint` dual-mode AD),
  and add Conformal Risk Control (`method="crc"` via `opifex.uncertainty.conformal.select_threshold_crc`)
  to `calibrate_mrm_guard`.
- Add pure-JAX closed-loop ego planners package (`diffav.planners`) with
  `ClosedLoopPlanner` protocol, `PlannerObservation`/`PlannerAction` PyTrees,
  kinematic bicycle rollout with actuator lag (`rollout_bicycle_controls`),
  `IDMRoutePlanner`, `PDMClosedPlanner`, and `DifferentiableMPCShieldPlanner`
  composing `opifex.solvers.qp.solve_qp` (higher-order CBF-QP safety filter and
  piecewise-jerk longitudinal speed QP) and `opifex.uncertainty.{selective,conformal}`
  (RCPS-calibrated `SelectiveMRMGuard` with pre-flight sample-size validation).
- Add N-model Rewarded Weight-Soups (`make_rewarded_soup`, `simplex_grid`) in
  `diffav.alignment.weight_soup` supporting arbitrary Flax NNX module hierarchies with
  isolated non-parameter buffer copies, and add `diffav.evaluation.promotion`
  (`evaluate_candidate_promotion`, `BinaryGuardrailSpec`, `ContinuousMetricSpec`,
  `pareto_nondominated_indices`) composing `calibrax.statistics.noninferiority`
  (Tango paired non-inferiority, Berger IUT promotion, Holm FWER rollback) and
  `calibrax.statistics.bootstrap.bootstrap_interval` (i.i.d. and block bootstrap).
- Add dataset-agnostic 3D `DrivingSceneBatch` PyTree intermediate representation
  (`diffav.core.scene`: right-handed FLU ego/world, OpenCV RDF camera, scalar-first
  `wxyz` unit quaternions, `AgentTrajectoryBatch`, `VectorMapBatch`,
  `ControlActionBatch`, `TrafficSignalBatch`, `ScenarioClock`), guarded third-order
  `cartesian_to_frenet` and `frenet_to_cartesian` conversions (`diffav.core.geometry`),
  `wod_dict_to_driving_scene_batch`, and `traffic_signal_track_from_wod_dict`
  (`diffav.adapters.wod`).
- Add PyTree-registered `SceneMaskBundle` (`diffav.core.masks`) and vectorized parallel
  masked Signal Temporal Logic quantitative robustness operators (`diffav.core.stl`:
  `Predicate`, `Negation`, `And`, `Or`, `Implies`, `Always`, `Eventually`, `Until`,
  `minish`, `maxish` with exact and `logsumexp`/`softmax` smooth semantics).
- Add rounded-box Minkowski signed clearance (`compute_rounded_box_distances` with `0.7`
  corner rounding), two-tier longitudinal `compute_time_to_collision`, dynamic
  `TrafficSignalTrack` + `compute_red_light_violation` across all ten WOSAC 2025
  metametric features (`active_weight_sum == 1.0`), and a hermetic subprocess oracle
  protocol (`diffav.evaluation.wosac_oracle`).
- Add `DiffusionELBOScorer` implementing `artifex` `LogProbScorer` (`.bind(model)`)
  wired into `DPOAlignmentTrainer.artifex_trainer`, differentiable 8-class STL
  traffic-rule specifications in `compute_scenario_reward`, and checkpoint-restored
  StableHLO `.mlir` + `.jax_export` serialization in `scripts/export_stablehlo.py`.
- The Modal launcher runs examples on a GPU (`--task examples`, an L4 by default) with
  deterministic kernels and WOD from the data Volume, writing each script's log and
  figures to the `diffav-example-outputs` volume and fetching them into `--out`;
  `--task fetch` downloads a run whose client detached.
- The Modal launcher runs the test-time guidance sweep (`--task guidance`) against the
  staged checkpoint, as it already ran the DPO ablation; both benchmarks write their CSV
  under the checkpoints Volume. The deploy guide stages only the training shards a run
  reads: `train_wod.py` streams shards in name order and stops at `--max-scenarios`, so
  the recorded `wod-physics-tier0` run needs the first 17 shards, not the full split.

### Fixed

- Fail closed into controlled MRM braking when `cbf_qp_safety_filter` does not converge in
  `DifferentiableMPCShieldPlanner.plan`, eliminate duplicate `idm_acceleration` calls inside
  `PDMClosedPlanner` proposal rollouts, and support optional rounded-OBB `box_dimensions`
  clearances in `PlannerObservation` / `PDMClosedPlanner` and STL `compute_scenario_reward`.
- Hoist `TrajectoryDiffusionModel._apply_guidance` `@jax.custom_jvp` onto single-evaluation
  `jax.linearize` with finite residual sanitization so `grad(vmap)` and `vmap(grad)` stay
  finite across mixed finite/non-finite lanes, route `ScenarioSteeringTrainer.steer_step`
  through the compiled DPO step, avoid duplicate host score copies in `build_steering_pairs`,
  JIT-compile post-accumulation updates in `map_conditioned_dpo_step`, and add a compiled
  zero-host-sync `TrajectoryTrainer.train_epoch_scanned` (`jax.lax.scan`) epoch loop.
- **Breaking**: Remove the backward-compatibility re-export of `compute_rounded_box_distances`
  from `diffav.evaluation` (import from `diffav.core.geometry`), add paired
  `evaluate_bakeoff_promotion` to `benchmarks/steering_bakeoff.py`, synchronize installation
  and alignment docs, and add `examples/advanced/planners_and_safety.py`.
- Fix degenerate zero-area core polygon sign inversion at `corner_rounding_factor = 1.0`
  (exact analytic capsule geometry) in `compute_rounded_box_distances`, move the unified
  Minkowski rounded-OBB/capsule distance and `pairwise_collision_penalty` primitives into
  `diffav.core.geometry`, and wire optional `box_dimensions` rounded-OBB clearances into
  `DiffAVPhysicsLoss` and `CollisionReward`/`SafetyReward`.
- Harden `calibrate_mrm_guard` against `NaN`/out-of-range losses, underfilled Hoeffding
  sample counts, and uncalibrated random-scoring AURC warrants; upgrade
  `cbf_qp_safety_filter` to exact bicycle curvature `tan(delta) / L` with top-K
  multi-obstacle slack-lifted QP constraints; wire `DifferentiableMPCShieldPlanner`
  through `solve_piecewise_jerk_speed_qp` and closed-loop Pure-Pursuit tracking; and guard
  `N == 0` / `M <= 1` empty-agent and degenerate-route planner inputs.
- Harden `diffav.evaluation.promotion` (`evaluate_candidate_promotion` and
  `pareto_nondominated_indices`) to reject non-finite inputs, mismatched spec keys, and
  invalid `block_length > n`, and switch bootstrap confidence intervals to
  `bootstrap_method="bca"` with a constant-difference fallback.
- Record non-dominated Pareto-front cell tags in `benchmarks/steering_bakeoff.py` reports
  and complete `diffav.planners` and `diffav.evaluation.promotion` API reference pages.
- Delegate `TrajectoryDiffusionModel` velocity-prediction targets, clean-state
  reconstruction, and Min-SNR-gamma timestep weighting to `artifex` `NoiseSchedule`
  (`predict_v`, `predict_start_from_v`, `snr`) to eliminate float32 `1 - alpha_bar`
  cancellation at low timesteps, guard lane-centerline distance square roots with
  `substrax.math.safe_sqrt` and remove duplicate `_divide_no_nan` in
  `diffav.core.geometry`, batch candidate-pool host transfers in
  `diffav.alignment.steering_spine`, wrap `build_dpo_arm` and
  `ScenarioMiner._train_steering_expert` optimizers with `optax.apply_if_finite` via
  `create_finite_guarded_optimizer`, and slice eager `WODSource.get_batch_at` batches
  on host NumPy arrays before device transfer while preserving `jax.jit` traceability.
- Declare `flatbuffers>=25.12` in core runtime dependencies so `jax.export.Exported`
  serialization works without `diffav[wod]`, guard `nan_safe_gradients` and
  `build_optimizer` (`optax.apply_if_finite`) against both `NaN` and `±Inf` values,
  preserve finite forward- and reverse-mode derivatives when guidance gradients are
  non-finite via a custom JVP in `TrajectoryDiffusionModel._apply_guidance`, preserve
  input mask dtypes in `MapCroppingOperator` without `int64` truncation warnings,
  isolate cloned device buffers via `nnx.clone(..., arrays=True)`, and consolidate
  trainer step benchmarks onto bare-metal CodSpeed (`codspeed.yml`) in place of the
  variable-CPU `ubuntu-latest` wall-clock workflow.
- Gate all-`False` `scene_token_valid` cross-attention outputs and gradients to exact
  zero in `FactorizedSceneBackbone`, exclude invalid polyline slots from `MapEncoder`
  EGNN adjacency graphs, mask padded tokens across all `SceneFusionOperator` fusion
  strategies, mask padded agents in `DiffAVPhysicsLoss._compute_momentum_loss`, and
  exclude invalid neighbour slots from `WosacMetametric` nearest-object distances and
  scenario-level indication likelihoods.
- Enforce strict preference dominance in `build_steering_pairs` (dropping tied feasible
  pairs and returning `None` on all-tied pools), evaluate log-space Beer-Lambert
  transmittance (`<= 1.0` at zero density) in `LiDARRayCaster` and `NeRFRenderer`, and
  constrain `ScenarioMiner.adversarial_search` perturbations to physical `[x, y, vx, vy]`
  state while regenerating reference predictions from the exact perturbed `SceneContext`.
- A checkpoint is labelled with the updates it holds. `TrajectoryTrainer` saved under the
  index of the step it had just run, so the checkpoint at step 1000 held 1001 updates, and a
  resumed run restored step 1000, ran it again and saved step 1000 a second time, which
  format 3 refuses. It now saves after counting the step, and a resumed run continues at
  the next one. `scripts/train_wod.py` labels its periodic saves the same way and leaves a
  multiple of `--checkpoint-every` that equals `--steps` to its final save, which it used to
  collide with. A root written before this release holds one more update than its label.
- Training on Modal failed before the first step with `No module named 'IPython'`: the
  trainer reaches `fastprogress` through opifex, artifex and blackjax, and fastprogress
  1.1.5 imports IPython at module level without declaring it, which the image, installed
  without development tools, does not have. The lock takes fastprogress 1.1.6, where that
  import happens only when a notebook display is requested, and a test imports the trainer
  in a child interpreter with IPython blocked.
- `WODSource.element_spec` declares the dtypes `get_batch_at` emits. The batches are JAX
  arrays, so `int64` scenario fields such as `state/all/valid` arrive as `int32` while
  x64 is off, but the spec described the host arrays and declared `int64`. The spec is now
  datarax's `device_spec` of the first scenario, which needs `datarax>=0.1.9`: from that
  release `array_to_spec` describes a value exactly as given.

## [0.1.2] - 2026-09-09

### Changed

- `resolve_wrapped_indices` is imported from `datarax.sources`, its public home in
  datarax 0.1.7; the private `datarax.sources._source_base` path this package used is
  gone there, so the floor is `datarax>=0.1.7`.

## [0.1.1] - 2026-09-09

### Changed

- The Avitai siblings install from PyPI at `datarax>=0.1.6`, `avitai-artifex>=0.1.5`,
  `opifex>=0.2.2`, `calibrax>=0.1.5` and the new `substrax>=0.1.4`; the git-tag sources
  and the calibrax override are gone. The runtime floors are jax 0.11.1, flax 0.12.9,
  orbax-checkpoint 0.11.33, numpy 2.1 and Python 3.12.
- `DiffAVCheckpointManager` composes substrax's `OrbaxCheckpointStore` directly (the
  opifex path it imported is a re-export of the same class). Checkpoints written by earlier
  releases restore unchanged: substrax 0.1.5 places every array on the device of its target
  leaf, so a run saved on `cuda:0` restores in a CPU-only process. A step whose data cannot
  be read or does not match the model raises `CheckpointCorruptError` from the store's error
  instead of relying on the store to report it as missing.
- Per-step FLOPs are XLA's cost analysis of the lowered step (calibrax 0.1.3); the figures
  are larger than the parameter-count estimate they replace, and a step containing a custom
  call with no cost model raises `FlopsUnavailableError`.
- artifex 0.1.5 builds encoder dropout whenever `dropout_rate > 0`; the named `dropout`
  rng stream the tokenizer and `scripts/train_wod.py` added to activate it is gone, and the
  encoder tests assert the behaviour with plain rngs.

### Removed

- `diffav.core.distributed` (`DistributedConfig`, `create_device_mesh`, `shard_batch`,
  `get_data_parallel_sharding`). The mesh comes from substrax:
  `DeviceMeshManager.create_device_mesh({"data": jax.device_count()})`, the batch sharding
  from `substrax.spmd.create_data_parallel_sharding` and the placement from
  `substrax.spmd.place_batch_on_shards`. The `(data, model, pipeline)` mesh shape, the
  `"fsdp"`/`"mp"` placeholders that raised `NotImplementedError`, and the single-device
  collapse of any requested shape are gone with it; the trainers' `train_step_distributed`
  is unchanged and takes any `jax.sharding.Mesh`.

### Added

- **Scenario steering strategies**: ranked-DPO training on reward-ranked,
  feasibility-gated pairs sampled from the current policy; weight-soup
  parameter interpolation between the base model and a fine-tuned expert;
  and test-time reward-gradient guidance in the diffusion model's
  clean-estimate space — all selectable from one `steer()` configuration.
- **WOSAC-style realism metametric**: per-feature histogram log-likelihood
  scoring against the 2025 challenge configuration, with reference-pinned
  estimators and kinematic features derived via central differences.
- **Steering bake-off harness** in `benchmarks/` scoring adversariality,
  realism, and feasibility per strategy/strength cell with calibrax
  reporting, plus Modal launchers (`deploy/modal_app.py`) for managed
  A100/H100 runs.
- **Batched scenario generation**: `MinerConfig.batch_size` drives vmapped
  sampling chunks with per-scenario keys.
- **Typed evaluation seam**: the `TrajectorySampler` protocol at the
  evaluation runner, a PEP 561 `py.typed` marker, and import-linter
  contracts covering every package layer.
- **CI workflow suite**: marker-tiered fast gate, full-suite coverage gate,
  quality/security/build/docs/publish lanes, a benchmark regression guard
  with a persistent baseline, and a Docker build lane.
- **Container image**: CUDA 12.6 runtime base with CPU fallback, frozen
  lockfile sync, and a non-root runtime user.

### Changed

- **BREAKING — the project is renamed from Simulacrax to DiffAV.** The
  distribution and import package are now `diffav` (`import diffav`,
  `pip install diffav`); the repository is
  [avitai/DiffAV](https://github.com/avitai/DiffAV) and the documentation
  moves to <https://diffav.readthedocs.io>. The `SIMULACRAX_*` environment
  variables are now `DIFFAV_*`, the generated backend file is `.diffav.env`,
  and the `Simulacrax`-prefixed classes (`SimulacraxPhysicsLoss`,
  `SimulacraxPhysicsConfig`, `SimulacraxCheckpointManager`,
  `SimulacraxScenarioMiner`) are `DiffAV`-prefixed. No release carried the
  old name, so no compatibility shim is provided.
- `adversarial_search` explores exactly its budget of candidates, filters by
  a severity threshold, accepts caller-supplied keys with a documented
  reproducibility contract, and attaches predictions regenerated on the
  perturbed context.
- The metrics dashboard renders the SDK's own report shape as an overall
  group and fails fast on unrenderable reports or unknown key prefixes.
- The road-boundary penalty is a hinge on the signed distance to oriented
  road edges; physics losses apply to model predictions with a traced epoch.
- DPO log-probability estimation shares (timestep, noise) draws between the
  policy and reference passes so sampling noise cancels in the log-ratio.
- Trainer stability handling wires real check/rollback/recovery semantics,
  honest NaN detection, opt-in FLOPs profiling, and truthful learning-rate
  reporting; both distributed paths compile their step exactly once.
- WOD parsing is validity-aware (padding rows never become agents) and
  submissions emit the full proto field set.
- Sensor simulation fixes: streak density semantics, LiDAR grid anchoring
  and step-scaled opacity, wired horizontal field of view, and
  camera-relative NeRF encoding.
- Occupancy continuity loss differentiates along the correct grid axes with
  interior-only stencils; configuration coupling is validated.

### Removed

- The constant-reward steering blend (zero gradient) and the synthetic
  preference pairs built from alternating identical samples.
- Dead abstractions: unused core config dataclasses, unconsumed protocols,
  orphaned domain types, unused data fields, and the bespoke CI workflows.
