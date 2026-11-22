"""Shared pytest marker policy for the active pearson_py suite."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from hypothesis import settings

# Hypothesis profiles: "ci" derandomizes so matrix runs are reproducible and
# never depend on a shared example database; "dev" keeps randomized search
# with printable reproduction blobs. Select via HYPOTHESIS_PROFILE.
settings.register_profile("ci", derandomize=True, print_blob=True)
settings.register_profile("dev", print_blob=True)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))


MODULE_MARKERS = {
    "test_basic.py": ("core",),
    "test_api_truthfulness.py": ("core", "protocol"),
    "test_beta_numerics.py": ("numerical",),
    "test_distribution_contracts.py": ("core", "protocol"),
    "test_fitting.py": ("core", "stochastic"),
    "test_high_precision_oracles.py": ("reference", "numerical"),
    "test_log_consistency.py": ("core", "numerical"),
    "test_pearson_boundary_classification.py": ("core", "numerical"),
    "test_pearson_system_coefficients.py": ("core", "numerical"),
    "test_property_based.py": ("property", "numerical"),
    "test_public_api_matrix.py": ("core", "protocol"),
    "test_research_oracle_matrix.py": ("reference", "numerical"),
    "test_scipy_protocol.py": ("protocol",),
    "test_scipy_reference_families.py": ("core", "reference", "protocol"),
    "test_shifted_symmetric_bounded_types.py": ("core", "numerical"),
    "test_type4_moments.py": ("numerical",),
    "test_type4_property_based.py": ("property", "numerical"),
}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Apply purpose markers consistently without scattering boilerplate."""
    for item in items:
        markers = MODULE_MARKERS.get(Path(str(item.fspath)).name, ())
        for marker in markers:
            item.add_marker(getattr(pytest.mark, marker))
