"""[A] ModelSpec: the hand-off contract between people.

A person shares a model only as a ``ModelSpec`` factory function committed on main, for example::

    def best_adhd_spec() -> ModelSpec:
        return ModelSpec(name="lgbm-tuned", blocks=["meta_clean"],
                         make=lambda: Pipeline([("blocks", BlockSelector(["meta_clean"])), ...]))

``make()`` must return a FRESH sklearn estimator or Pipeline (a new object on every call) whose first
step is ``BlockSelector(blocks)``. Because of that, every spec accepts the same combined feature
frame from ``features.load_features`` and ``run_cv`` can load the union of the blocks once.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from sklearn.pipeline import Pipeline

from src.features import BlockSelector


@dataclass
class ModelSpec:
    name: str
    blocks: list[str]
    make: Callable[[], Any]
    notes: str = ""

    def fresh(self):
        """A new, unfitted estimator (checked against the contract)."""
        est = self.make()
        first = est.steps[0][1] if isinstance(est, Pipeline) else None
        if not isinstance(first, BlockSelector):
            raise ValueError(f"spec '{self.name}': make() must return a Pipeline that starts with "
                             "BlockSelector(blocks)")
        if list(first.blocks) != list(self.blocks):
            raise ValueError(f"spec '{self.name}': BlockSelector{list(first.blocks)} does not match "
                             f"spec.blocks {list(self.blocks)}")
        return est

    def check(self) -> None:
        """Raise if make() breaks the contract (not a Pipeline starting with BlockSelector(blocks),
        or the same object returned twice)."""
        a, b = self.fresh(), self.fresh()
        if a is b:
            raise ValueError(f"spec '{self.name}': make() returned the same object twice; it must "
                             "build a new estimator on every call")

    def describe(self) -> dict:
        """JSON-friendly summary stored in the results row."""
        return {"name": self.name, "blocks": list(self.blocks), "notes": self.notes}
