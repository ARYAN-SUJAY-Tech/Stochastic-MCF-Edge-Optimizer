"""Sanity tests for Tracks 1-3 and the shared package.  Run from the repo root:  python -m pytest -q"""
import numpy as np
import pytest

from edgeopt.config import Config
from edgeopt.network import load_network
from edgeopt.paths import PathCache
from edgeopt.routing import solve_fixed_placement
from tracks.track1_easy_lp import solve_relaxation
from tracks.track2_hard_milp import solve_hard_milp
from tracks.track3_probabilistic import run, sample_systematic, sample_weighted

DATA = "data/janos-us.txt"


@pytest.fixture(scope="module")
def inst():
    cfg = Config.load("config.json", budget_factor=0, budget=150000.0, demand_scale=0.001, n_trials=100)
    return cfg, load_network(DATA, cfg)


# ---------------------------------------------------------------- loader
def test_janos_native_loads_as_in_report(inst):
    cfg, net = inst
    assert (net.n, net.m, len(net.src_nodes)) == (26, 84, 26)
    assert net.volume.sum() == pytest.approx(80000 * cfg.demand_scale)
    assert set(net.mod_cap) == {64.0}


# ---------------------------------------------------------------- Track 3 sampling (no solver needed)
def test_systematic_sampling_keeps_marginals():
    y = np.array([1.0, 0.6, 0.4, 0.5, 0.5, 0.0, 1.0])          # sums to K = 4
    rng, K, n = np.random.default_rng(0), 4, 20000
    hits = np.zeros(len(y))
    for _ in range(n):
        S = sample_systematic(y, K, rng)
        assert len(set(S)) == K
        hits[list(S)] += 1
    freq = hits / n
    assert freq[0] == 1.0 and freq[6] == 1.0 and freq[5] == 0.0   # y=1 always in, y=0 never
    assert np.allclose(freq, y, atol=0.02)                         # P(i in S) = y_i


def test_weighted_sampling_returns_k_distinct():
    y = np.array([1.0, 0.6, 0.4, 0.5, 0.5, 0.0, 1.0])
    rng = np.random.default_rng(1)
    for _ in range(200):
        assert len(set(sample_weighted(y, 4, rng))) == 4


# ---------------------------------------------------------------- tracks agree
def test_bounds_chain_and_verifier(inst):
    cfg, net = inst
    lp = solve_relaxation(net, cfg)
    out = run(net, cfg, relax=lp)
    assert out["best"] is not None, "Track 3 found no feasible placement"
    z_heur = out["best"][1]["objective"]
    cache = PathCache(net, cfg.k_paths)
    milp = solve_hard_milp(net, cache, cfg)
    assert milp["feasible"]
    tol = 1e-6 * lp["objective"]
    assert lp["objective"] <= milp["objective"] + tol           # LB <= MILP
    assert milp["objective"] <= z_heur + tol                    # MILP <= heuristic
    # Track 2's placement re-solved by the shared sub-problem must give the same objective
    ver = solve_fixed_placement(net, milp["servers"], cache, cfg)
    assert ver["feasible"] and ver["objective"] == pytest.approx(milp["objective"], rel=1e-6)
    # CapEx respected
    assert out["best"][1]["capex"] <= cfg.budget + 1e-6 and milp["capex"] <= cfg.budget + 1e-6


def test_track3_is_reproducible_with_seed(inst):
    cfg, net = inst
    lp = solve_relaxation(net, cfg)
    a, b = run(net, cfg, relax=lp), run(net, cfg, relax=lp)
    assert a["history"] == b["history"] and a["best"][0] == b["best"][0]


def test_infeasible_budget_gives_helpful_error(inst):
    cfg, net = inst
    tight = Config.load("config.json", budget_factor=0, budget=1.0, demand_scale=0.001)
    with pytest.raises(RuntimeError, match="cheapest way"):
        solve_relaxation(net, tight)
