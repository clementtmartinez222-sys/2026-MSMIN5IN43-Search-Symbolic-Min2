import sys
from pathlib import Path
import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from benchmarks import get_benchmarks, Problem, BudgetExceeded
from landscape import analyze_problem
from algorithms import ALGO_REGISTRY


def _get_eval_count(prob):
    for attr in ("evals", "n_evals", "eval_count", "count"):
        if hasattr(prob, attr):
            return getattr(prob, attr)
    raise AttributeError(f"Compteur introuvable dans {vars(prob)}")


def test_budget_strictly_respected():
    """Vérifie qu'aucun algorithme ne dépasse max_evals."""
    max_evals = 120
    problems = get_benchmarks(dim_cont=5, max_evals=max_evals)

    for prob in problems:
        for algo_name, algo_fn in ALGO_REGISTRY.items():
            prob.reset()
            best_fit = algo_fn(prob, seed=42)
            count = _get_eval_count(prob)
            assert count <= max_evals, f"{algo_name} a dépassé le budget sur {prob.name}: {count} > {max_evals}"
            assert np.isfinite(best_fit), f"Fitness non finie pour {algo_name} sur {prob.name}"


def test_budget_exceeded_exception():
    """Vérifie que l'appel au-delà du budget lève bien BudgetExceeded."""
    prob = Problem("Test", lambda x: float(np.sum(x**2)), dim=3, mode="continuous", bounds=(-5, 5), max_evals=1)
    _ = prob(np.ones(3))
    with pytest.raises(BudgetExceeded):
        _ = prob(np.ones(3))


def test_determinism_with_fixed_seed():
    """Vérifie qu'à graine fixe, deux exécutions donnent exactement le même résultat."""
    prob1 = get_benchmarks(dim_cont=5, max_evals=200)[2]
    prob2 = get_benchmarks(dim_cont=5, max_evals=200)[2]

    for algo_name, algo_fn in ALGO_REGISTRY.items():
        prob1.reset()
        prob2.reset()
        res1 = algo_fn(prob1, seed=123)
        res2 = algo_fn(prob2, seed=123)
        assert res1 == pytest.approx(res2), f"Non-déterminisme détecté sur {algo_name}"


def test_combinatorial_permutations_valid():
    """Vérifie que les problèmes combinatoires (TSP et QAP) valident les permutations."""
    problems = {p.name: p for p in get_benchmarks(dim_cont=5, max_evals=50)}

    for name in ["TSP", "QAP"]:
        if name in problems:
            prob = problems[name]
            valid_perm = np.arange(prob.dim)
            val = prob(valid_perm)
            assert np.isfinite(val)
            assert sorted(valid_perm.tolist()) == list(range(prob.dim))


def test_failure_mode_flat_landscape():
    """Cas d'échec limite : paysage complètement plat (variance nulle)."""
    flat_prob = Problem(
        "Flat",
        lambda x: 42.0,
        dim=4,
        mode="continuous",
        bounds=(-5.0, 5.0),
        max_evals=2000,
    )
    metrics = analyze_problem(flat_prob)
    assert isinstance(metrics, dict)
    for k in ["r1", "Dispersion", "InfoContent"]:
        assert not np.isnan(metrics[k]), f"L'indicateur {k} a produit un NaN sur un paysage plat"


def test_failure_mode_minimal_budget():
    """Cas d'échec limite : budget minimal de 1 seule évaluation."""
    prob = get_benchmarks(dim_cont=4, max_evals=1)[0]
    for algo_name, algo_fn in ALGO_REGISTRY.items():
        prob.reset()
        best = algo_fn(prob, seed=7)
        assert _get_eval_count(prob) <= 1
        assert np.isfinite(best)
        