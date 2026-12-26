# Contributing

## Development Setup

```bash
# Clone and install all development dependencies (CPU backend)
git clone https://github.com/avitai/DiffAV.git
cd DiffAV
./setup.sh --backend cpu

# Install pre-commit hooks
uv run pre-commit install
```

## Running Tests

```bash
# Full test suite with coverage
uv run pytest -vv --cov=src/ --cov-report=term-missing

# Specific test file
uv run pytest tests/data/test_wod_source.py -v

# Skip slow tests
uv run pytest -m "not slow"
```

## Code Quality

All code must pass the following checks before committing:

```bash
# Lint and format
uv run ruff check src/ --fix
uv run ruff format src/

# Type checking & import-layer contracts
uv run --no-sync pyright
uv run --no-sync lint-imports

# Pre-commit (runs all hooks)
uv run --no-sync pre-commit run --all-files
```

### Style Guidelines

- **Line length**: 100 characters
- **Formatter**: Ruff (not Black or yapf)
- **Type checker**: Pyright (not mypy)
- **Docstrings**: Google style
- **Imports**: isort ordering via Ruff

### Data Containers

Use frozen dataclasses for all domain types:

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class MyType:
    """Description."""
    field: type
```

### Protocols

Use `typing.Protocol` with `@runtime_checkable` for dependency inversion:

```python
@runtime_checkable
class MyProtocol(Protocol):
    def method(self, x: InputType) -> OutputType: ...
```

## Pull Request Process

1. Create a feature branch from `main`
2. Write tests first (TDD), then implement
3. Ensure all tests pass and coverage >= 80%
4. Run `uv run pre-commit run --all-files`
5. Open a PR with a clear description of changes

## Project Structure

```
DiffAV/
├── src/diffav/           # Python package (importable as diffav)
│   ├── core/             # Domain types, 3D FLU scene IR, masks, STL, geometry, config
│   ├── data/             # Native CRC32C WOD source, parsers, operators, SceneTokenizer
│   ├── models/           # Factorized backbone, diffusion & flow models, trainer, checkpoints
│   ├── planners/         # Closed-loop ego planners, CBF-QP/MRM shield, SE(2) smoother
│   ├── physics/          # Bicycle/Ackerman kinematics and physics losses
│   ├── alignment/        # Rewards, preference pairs, DPO, Flow-GRPO, steering, weight soups
│   ├── evaluation/       # Motion metrics, WosacMetametric, oracle, promotion gates, dashboard
│   ├── occupancy/        # Differentiable rasterizer, FNO occupancy flow, continuity loss
│   ├── sensor/           # Differentiable NeRF skeleton, LiDAR ray caster, weather ops
│   ├── adapters/         # Dataset-to-DrivingSceneBatch converters and optional diffav[wod]
│   └── api/              # ScenarioMiner SDK and map-conditioned training workflows
├── tests/                # Test suite (mirrors src/diffav/)
├── docs/                 # Documentation (MkDocs Material + mkdocstrings)
├── examples/             # Jupytext percent-format scripts paired with notebooks
└── scripts/              # Training, StableHLO export, GPU verification, and docs scripts
```
