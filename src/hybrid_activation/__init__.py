"""Fractal-inspired hybrid activation: implementation and MNIST experiment protocol."""

from .activations import HybridActivation, RecursiveBaseline
from .config import CONFIG
from .models import METHODS, BenchmarkMLP, build_model, make_activation, make_initial_affine_state

__all__ = [
    "CONFIG", "METHODS", "HybridActivation", "RecursiveBaseline",
    "BenchmarkMLP", "build_model", "make_activation", "make_initial_affine_state",
]
