import numpy as np

from dbcm.core.numerics import directional_gradient_check as dgc
from dbcm.design import ProcessParameters
from dbcm.optim import AugmentedLagrangian
from dbcm.physics import RFFEnsembleSurrogate
from dbcm.problems import ProcessDesignProblem


def _data(rng, n=60):
    X = rng.uniform([0.2, 0.1], [0.9, 0.8], (n, 2))
    y = 3 * (X[:, 0] - 0.6) ** 2 + 2 * (X[:, 1] - 0.4) ** 2 + 0.01 * rng.standard_normal(n)
    return X, y


def test_surrogate_fit_gradients_domain_and_io(rng, tmp_path):
    X, y = _data(rng)
    s = RFFEnsembleSurrogate(lengthscale=0.8).fit(X, y)
    m, sd = s.predict(X)
    assert np.sqrt(np.mean((m - y) ** 2)) < 0.25 * y.std()
    assert np.all(sd > 0)
    x = np.array([0.5, 0.5])
    _, dm, _, dsd = s.gradient(x)
    assert dgc(lambda z: s.predict(z)[0][0], dm, x) < 1e-5
    assert dgc(lambda z: s.predict(z)[1][0], dsd, x) < 1e-4
    inside, _ = s.in_domain(np.array([[0.5, 0.5], [3.0, 3.0]]))
    assert inside.tolist() == [True, False]
    s.save(tmp_path / "s.npz")
    s2 = RFFEnsembleSurrogate.load(tmp_path / "s.npz")
    np.testing.assert_allclose(s2.predict(X[:3])[0], s.predict(X[:3])[0])


def test_process_optimization_stays_in_domain(rng):
    X, y = _data(rng)
    s = RFFEnsembleSurrogate(lengthscale=0.8).fit(X, y)
    pp = ProcessParameters(["power", "speed"], np.zeros(2), np.ones(2))
    pb = ProcessDesignProblem(s, pp, "minimize", kappa=1.0)
    ev = pb.evaluate(np.array([0.4, 0.6]))
    assert dgc(lambda z: pb.evaluate(z).f, ev.grad, np.array([0.4, 0.6])) < 1e-5
    assert dgc(lambda z: pb.evaluate(z).g[0], ev.dg[0], np.array([0.4, 0.6])) < 1e-5
    r = AugmentedLagrangian().run(pb, np.array([0.05, 0.95]))
    assert pb.evaluate(r.x).g[0] <= 1e-3
    np.testing.assert_allclose(r.x, [0.6, 0.4], atol=0.08)
