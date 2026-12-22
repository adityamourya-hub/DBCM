import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dbcm.physics import (
    EdgeSelector,
    IsotropicMaterial,
    LinearElasticitySolver,
    PointSelector,
    StructuredGrid,
)


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


@pytest.fixture
def small_cantilever():
    g = StructuredGrid(16, 8)
    s = LinearElasticitySolver(
        g, IsotropicMaterial(), [(EdgeSelector("left"), ("x", "y"))],
        [[(PointSelector(16, 4), 0.0, -1.0)], [(PointSelector(16, 8), 1.0, 0.0)]],
    )
    return g, s


def small_spec_dict(**over):
    d = {
        "name": "unit-test-cantilever",
        "physics": {
            "type": "linear_elasticity",
            "grid": {"nelx": 20, "nely": 10},
            "supports": [{"where": {"kind": "edge", "edge": "left"}}],
            "load_cases": [{"name": "tip", "forces": [{"where": {"kind": "point", "x": 20, "y": 5}, "fy": -1.0}]}],
        },
        "design": {"filter_radius": 1.5},
        "constraints": {"volume_fraction": 0.5},
        "optimizer": {"max_iter": 40},
        "generation": {"n_candidates": 2, "seed": 0},
        "verification": {"mc_samples": 4},
    }
    d.update(over)
    return d


@pytest.fixture
def spec_dict():
    return small_spec_dict()


@pytest.fixture
def db_url(tmp_path):
    """SQLite per test by default; set DBCM_TEST_DATABASE_URL to run against PostgreSQL (CI)."""
    import os

    url = os.environ.get("DBCM_TEST_DATABASE_URL")
    if not url:
        return f"sqlite:///{tmp_path / 'test.db'}"
    from sqlalchemy import create_engine

    from dbcm.service.store import metadata

    eng = create_engine(url)
    metadata.drop_all(eng)
    metadata.create_all(eng)
    eng.dispose()
    return url
