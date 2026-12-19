"""Benchmark MLP, activation factory, and deterministic initial affine state."""

import copy
import math

import torch
import torch.nn as nn

from .activations import HybridActivation, RecursiveBaseline
from .config import CONFIG

METHODS = (
    "sigmoid",
    "tanh",
    "relu",
    "silu",
    "recursive",
    "single_fixed",
    "single_learnable",
    "hybrid_fixed",
    "hybrid_learnable",
)


def make_activation(method, cfg=CONFIG):
    standard = {
        "sigmoid": nn.Sigmoid,
        "tanh": nn.Tanh,
        "relu": nn.ReLU,
        "silu": nn.SiLU,
        "recursive": RecursiveBaseline,
    }

    if method in standard:
        return standard[method]()

    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")

    settings = cfg["hybrid"]

    return HybridActivation(
        alpha=settings["alpha_initial"],
        epsilon=settings["epsilon"],
        a=settings["a"],
        b=settings["b"],
        N=settings["N"],
        learnable=method.endswith("_learnable"),
        single_frequency=method.startswith("single_"),
    )


class BenchmarkMLP(nn.Module):
    def __init__(self, method, cfg=CONFIG):
        super().__init__()

        widths = cfg["architecture"]

        self.affine_layers = nn.ModuleList([
            nn.Linear(d_in, d_out)
            for d_in, d_out in zip(widths[:-1], widths[1:])
        ])

        self.activations = nn.ModuleList([
            make_activation(method, cfg)
            for _ in range(len(widths) - 2)
        ])

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)

        for layer, activation in zip(self.affine_layers[:-1], self.activations):
            x = activation(layer(x))

        return self.affine_layers[-1](x)


def make_initial_affine_state(seed, cfg=CONFIG):
    """Glorot-uniform weights (U[-sqrt(6/(din+dout)), +...]) and zero biases."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    widths = cfg["architecture"]
    state = {}

    for index, (d_in, d_out) in enumerate(zip(widths[:-1], widths[1:])):
        limit = math.sqrt(6.0 / (d_in + d_out))

        weight = torch.empty((d_out, d_in), dtype=torch.float32)
        weight.uniform_(-limit, limit, generator=generator)

        state[f"{index}.weight"] = weight
        state[f"{index}.bias"] = torch.zeros(d_out, dtype=torch.float32)

    return state


def build_model(method, affine_state, device="cpu", cfg=CONFIG):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = BenchmarkMLP(method, cfg).to(device="cpu", dtype=torch.float32)

    model.affine_layers.load_state_dict(copy.deepcopy(affine_state))

    return model.to(device=device, dtype=torch.float32)
