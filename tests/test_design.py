import numpy as np
import pytest

from dbcm.design import (
    DensityField,
    PCAGenerator,
    ProcessParameters,
    RandomFieldGenerator,
    UniformGenerator,
    density_filter_matrix,
    heaviside,
)
from dbcm.physics import BoxSelector, StructuredGrid


def test_filter_rows_sum_to_one_and_identity_for_small_radius():
    g = StructuredGrid(10, 7)
    W = density_filter_matrix(g, 2.5)
    np.testing.assert_allclose(np.asarray(W.sum(axis=1)).ravel(), 1.0)
    assert (density_filter_matrix(g, 1.0) != density_filter_matrix(g, 1.0).T).nnz == 0
    np.testing.assert_allclose(density_filter_matrix(g, 0.9).toarray(), np.eye(g.n_elem))


def test_heaviside_limits_and_derivative():
    x = np.linspace(0, 1, 11)
    y, dy = heaviside(x, 8.0, 0.5)
    assert y[0] == pytest.approx(0.0, abs=1e-12) and y[-1] == pytest.approx(1.0)
    h = 1e-6
    fd = (heaviside(x + h, 8.0)[0] - heaviside(x - h, 8.0)[0]) / (2 * h)
    np.testing.assert_allclose(dy, fd, rtol=1e-5, atol=1e-8)


def test_passive_regions_and_volume_vector(rng):
    g = StructuredGrid(12, 6)
    f = DensityField(g, 1.5, passive_solid=[BoxSelector(0, 2, 0, 6)], passive_void=[BoxSelector(8, 10, 2, 4)])
    x = rng.uniform(0, 1, g.n_elem)
    rho = f.forward(x)
    assert np.all(rho[f.solid] == 1.0) and np.all(rho[f.void] == 0.0)
    a, b0 = f.volume_vector()
    assert float(a @ x + b0) == pytest.approx(float(np.mean(rho)))
    with pytest.raises(ValueError):
        DensityField(g, 1.5, passive_solid=[BoxSelector(0, 4, 0, 6)], passive_void=[BoxSelector(2, 6, 0, 6)])


def test_generators_respect_volume_and_bounds(rng):
    g = StructuredGrid(20, 10)
    X = RandomFieldGenerator(g, 0.4).sample(5, rng)
    assert X.shape == (5, g.n_elem)
    np.testing.assert_allclose(X.mean(axis=1), 0.4, atol=2e-3)
    assert X.min() >= 0.01 and X.max() <= 1.0
    assert np.all(X[0] == 0.4)  # baseline included
    assert np.std(X[1] - X[2]) > 0.05  # diverse
    np.testing.assert_allclose(UniformGenerator(g, 0.3).sample(2, rng), 0.3)


def test_pca_generator_roundtrip(tmp_path, rng):
    designs = rng.uniform(0, 1, (12, 50))
    p = PCAGenerator(n_components=12).fit(designs)
    z = p.encode(designs[:3])
    np.testing.assert_allclose(p.decode(z), designs[:3], atol=1e-10)
    s = p.sample(4, rng)
    assert s.shape == (4, 50) and s.min() >= 0 and s.max() <= 1
    p.save(tmp_path / "pca.npz")
    q = PCAGenerator.load(tmp_path / "pca.npz")
    np.testing.assert_allclose(q.decode(z), p.decode(z))


def test_process_parameters_normalization():
    pp = ProcessParameters(["power", "speed"], np.array([100.0, 0.5]), np.array([400.0, 2.0]))
    x = np.array([0.5, 1.0])
    assert pp.as_dict(x) == {"power": 250.0, "speed": 2.0}
    np.testing.assert_allclose(pp.normalize(pp.forward(x)), x)
    with pytest.raises(ValueError):
        ProcessParameters(["a"], np.array([1.0]), np.array([1.0]))
