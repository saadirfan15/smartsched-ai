"""Stage 1: CSP formulation, heuristics, propagation and backtracking search."""

from .solver import BacktrackingSolver, SolverConfig, SolverResult, SolverStats, solve
from .variables import CSPModel

__all__ = ["BacktrackingSolver", "CSPModel", "SolverConfig", "SolverResult", "SolverStats", "solve"]
