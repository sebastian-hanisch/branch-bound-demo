"""Zahlen zur Korrelation Wert/Gewicht aus README, App und bb_scenario.py (20 Pakete, Gewichtslimit 50 %)."""

import statistics

import pytest

from bb_bound import lp_relaxation_bound
from bb_evaluation import bound_comparison
from bb_scenario import generate_instance
from bb_constants import MAX_NODES_EXPLORED
from bb_solver import solve


def _strong_nodes(correlation, seed):
    return len(solve(generate_instance(20, 0.5, correlation, seed), lp_relaxation_bound).nodes)


@pytest.mark.parametrize("correlation,largest", [(0.0, 265), (0.95, 551)])
def test_strong_bound_node_counts_over_40_seeds(correlation, largest):
    nodes = [_strong_nodes(correlation, seed) for seed in range(40)]
    assert 85 <= statistics.median(nodes) <= 95 and max(nodes) == largest


def test_preset_seed_3():
    assert (_strong_nodes(0.0, 3), _strong_nodes(0.95, 3)) == (107, 87)


def _factor(correlation, seed):
    c = bound_comparison(generate_instance(20, 0.5, correlation, seed), max_nodes=MAX_NODES_EXPLORED)
    return c["weak_stats"]["nodes_explored"] / c["strong_stats"]["nodes_explored"]


@pytest.mark.parametrize("correlation,median,seed_3", [(0.0, 240, 591), (0.95, 640, 159)])
def test_weak_to_strong_factor(correlation, median, seed_3):
    factors = [_factor(correlation, seed) for seed in range(40)]
    assert statistics.median(factors) == pytest.approx(median, rel=0.03) and round(factors[3]) == seed_3
