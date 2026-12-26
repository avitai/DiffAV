"""Architecture contract tests for import-linter acyclic sibling rules."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest


_PYPROJECT_PATH = Path(__file__).resolve().parents[2] / "pyproject.toml"


class TestAcyclicSiblingsContract:
    """Verify pyproject.toml declares acyclic_siblings and rejects planted cycles."""

    def test_pyproject_declares_acyclic_siblings_for_diffav(self) -> None:
        """pyproject.toml enforces acyclic_siblings across diffav subpackages."""
        with _PYPROJECT_PATH.open("rb") as f:
            data = tomllib.load(f)
        contracts = data["tool"]["importlinter"]["contracts"]
        acyclic = [c for c in contracts if c.get("type") == "acyclic_siblings"]
        assert acyclic, "Expected an acyclic_siblings contract under [tool.importlinter]"
        assert any("diffav" in c.get("ancestors", []) for c in acyclic)

    def test_acyclic_siblings_detects_planted_cycle_and_accepts_dag(self) -> None:
        """Positive control: a planted sibling cycle fails while an acyclic graph passes."""
        grimp = pytest.importorskip("grimp")
        importlinter_cfg = pytest.importorskip("importlinter.configuration")
        acyclic_mod = pytest.importorskip("importlinter.contracts.acyclic_siblings")
        importlinter_cfg.configure()
        contract = acyclic_mod.AcyclicSiblingsContract(
            name="Planted cycle check",
            session_options={"root_package": "diffav"},
            contract_options={"ancestors": ["diffav"]},
        )

        cyclic_graph = grimp.ImportGraph()
        for mod in ("diffav", "diffav.alpha", "diffav.beta"):
            cyclic_graph.add_module(mod)
        cyclic_graph.add_import(importer="diffav.alpha", imported="diffav.beta")
        cyclic_graph.add_import(importer="diffav.beta", imported="diffav.alpha")
        cyclic_result = contract.check(cyclic_graph, verbose=False)
        assert cyclic_result.kept is False

        acyclic_graph = grimp.ImportGraph()
        for mod in ("diffav", "diffav.alpha", "diffav.beta"):
            acyclic_graph.add_module(mod)
        acyclic_graph.add_import(importer="diffav.alpha", imported="diffav.beta")
        acyclic_result = contract.check(acyclic_graph, verbose=False)
        assert acyclic_result.kept is True
